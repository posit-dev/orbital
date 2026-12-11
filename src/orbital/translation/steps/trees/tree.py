"""Prase tree definitions and return a graph of nodes."""

import typing

import ibis
import numpy as np
from ibis.expr.operations import Literal

from ...translator import Translator
from ...variables import VariablesGroup


def folded_to_constant(expr: ibis.Expr) -> bool:
    """Whether ``expr`` folded down to a literal and carries no computation.

    Used by the ``separate_trees`` layout to decide what is worth materialising
    as its own column. A vote the optimizer reduced to a constant computes
    nothing, so giving it a column spends SQL size and a parallel slot on a
    value the engine could inline. This is common for XGBoost multiclass, where
    each booster tree belongs to a single class and its votes for the remaining
    classes are structurally zero, and for stump trees that hold one leaf.

    :param expr: The vote or tree expression to inspect
    """
    return isinstance(expr.op(), Literal)


def float32_split_threshold(threshold: float, mode: str) -> float:
    """Double threshold that splits double values as ONNX splits them in float32.

    ONNX compares ``float32(x)`` with the float32 threshold ``t``. A double
    such as 19.65 is larger than ``t = float32(19.65)`` but rounds to it, so
    ``x <= t`` would send it down the wrong branch. The returned bound is the
    largest double rounding to ``t`` or below (for ``<=`` and ``>``) or the
    smallest double rounding to ``t`` or above (for ``<`` and ``>=``).
    Float32 inputs compare the same against ``t`` and against the bound.

    :param threshold: The float32 split threshold stored in the ONNX node
    :param mode: The ONNX branch mode of the node
    """
    t = np.float32(threshold)
    if mode in ("BRANCH_LEQ", "BRANCH_GT"):
        above = np.nextafter(t, np.float32(np.inf))
        bound = (np.float64(t) + np.float64(above)) / 2
        if np.float32(bound) > t:
            bound = np.nextafter(bound, -np.inf)
    elif mode in ("BRANCH_LT", "BRANCH_GTE"):
        below = np.nextafter(t, np.float32(-np.inf))
        bound = (np.float64(below) + np.float64(t)) / 2
        if np.float32(bound) < t:
            bound = np.nextafter(bound, np.inf)
    else:
        return threshold
    return float(bound)


class BranchConditionCreator:
    """Factory for branch conditions that reuses preserved feature columns."""

    def __init__(
        self,
        translator: Translator,
        input_expr: typing.Union[ibis.Expr, VariablesGroup],
    ) -> None:
        """Set up reusable branch conditions for tree traversal.

        :param translator: The [orbital.translation.translator.Translator][] instance
            that preserves intermediate expressions and holds ONNX node metadata.
        :param input_expr: The expression or
            [orbital.translation.variables.VariablesGroup][] providing the features
            consumed by the tree.
        """
        self._translator = translator
        self._ordered_features = self._prepare_features(input_expr)
        self._conditions = self._prepare_conditions()

    def _prepare_features(
        self, input_expr: typing.Union[ibis.Expr, VariablesGroup]
    ) -> list[ibis.Expr]:
        if isinstance(input_expr, VariablesGroup):
            features: list[ibis.Expr] = input_expr.values_value()
        else:
            features = typing.cast(list[ibis.Expr], [input_expr])

        renamed_features = [
            feature.name(self._translator.variable_unique_short_alias("cnf"))
            for feature in features
        ]
        # `node["feature_id"]` is a 0-based index into this preserved list, so we
        # return it directly instead of building a mapping keyed by feature id.
        return self._translator.preserve(*renamed_features)

    def _condition_expression(
        self,
        feature_expr: ibis.Expr,
        threshold_expr: ibis.Expr,
        mode: str,
    ) -> ibis.Expr:
        if mode == "BRANCH_LEQ":
            return feature_expr <= threshold_expr
        if mode == "BRANCH_LT":
            return feature_expr < threshold_expr
        if mode == "BRANCH_GTE":
            return feature_expr >= threshold_expr
        if mode == "BRANCH_GT":
            return feature_expr > threshold_expr
        if mode == "BRANCH_EQ":
            return feature_expr == threshold_expr
        if mode == "BRANCH_NEQ":
            return feature_expr != threshold_expr

        raise NotImplementedError(f"Unsupported node mode: {mode}")

    def _prepare_conditions(self) -> dict[tuple[int, str, float, bool], ibis.Expr]:
        node_modes = typing.cast(list[str], self._translator._attributes["nodes_modes"])
        node_featureids = typing.cast(
            list[int], self._translator._attributes["nodes_featureids"]
        )
        node_thresholds = typing.cast(
            list[float], self._translator._attributes["nodes_values"]
        )
        node_missing_tracks_true = typing.cast(
            list[int], self._translator._attributes["nodes_missing_value_tracks_true"]
        ) or [0] * len(node_modes)

        keys_to_preserve: dict[tuple[int, str, float, bool], ibis.Expr] = {}

        for feature_id, mode, threshold, missing_tracks_true in zip(
            node_featureids, node_modes, node_thresholds, node_missing_tracks_true
        ):
            if mode == "LEAF":
                continue
            key = (feature_id, mode, threshold, bool(missing_tracks_true))
            if key in keys_to_preserve:
                continue

            feature_expr = self._ordered_features[feature_id]
            threshold_expr = ibis.literal(float32_split_threshold(threshold, mode))
            raw_condition = self._condition_expression(
                feature_expr, threshold_expr, mode
            )
            if missing_tracks_true:
                # A NULL feature makes the comparison NULL, which CASE WHEN
                # treats as false, so flagged nodes route NULL explicitly.
                raw_condition = raw_condition | feature_expr.isnull()
            named_expression = raw_condition.name(
                self._translator.variable_unique_short_alias("cnc")
            )
            keys_to_preserve[key] = named_expression

        if not keys_to_preserve:
            return {}

        preserved_exprs = self._translator.preserve(*keys_to_preserve.values())
        return dict(zip(keys_to_preserve.keys(), preserved_exprs))

    def create_condition(self, node: dict) -> ibis.Expr:
        """Return a preserved comparison expression for the given branch node."""
        key = (
            node["feature_id"],
            node["mode"],
            node["treshold"],
            node["missing_tracks_true"],
        )
        return self._conditions[key]


def build_tree(translator: Translator) -> dict[int, dict[int, dict]]:
    """Build a tree based on nested dictionaries of nodes."""
    # The legacy TreeEnsemble* ops emitted by skl2onnx implement aggregation by
    # summing leaf weights (pre-scaled by 1/n_trees for Random Forests). The
    # ONNX-ML v5 TreeEnsemble op adds an explicit aggregate_function attribute
    # that orbital does not yet honour - refuse anything other than SUM so we
    # do not silently return wrong predictions.
    aggregate_function = translator._attributes.get("aggregate_function")
    if aggregate_function is not None and aggregate_function not in ("SUM", b"SUM", 1):
        raise NotImplementedError(
            f"Tree aggregate_function={aggregate_function!r} is not supported; "
            "orbital currently only handles SUM aggregation."
        )
    nodes_treeids = typing.cast(list[int], translator._attributes["nodes_treeids"])
    nodes_nodeids = typing.cast(list[int], translator._attributes["nodes_nodeids"])
    nodes_modes = typing.cast(list[str], translator._attributes["nodes_modes"])
    nodes_truenodeids = typing.cast(
        list[int], translator._attributes["nodes_truenodeids"]
    )
    nodes_falsenodeids = typing.cast(
        list[int], translator._attributes["nodes_falsenodeids"]
    )
    nodes_thresholds = typing.cast(list[float], translator._attributes["nodes_values"])
    nodes_featureids = typing.cast(
        list[int], translator._attributes["nodes_featureids"]
    )
    nodes_missing_value_tracks_true = typing.cast(
        list[int], translator._attributes["nodes_missing_value_tracks_true"]
    ) or [0] * len(nodes_modes)
    node = translator._node

    # Assert a few things to ensure we don't ed up genearting a tree with wrong data
    # All entries related to branches should match in length
    assert (
        len(nodes_treeids)
        == len(nodes_nodeids)
        == len(nodes_modes)
        == len(nodes_truenodeids)
        == len(nodes_falsenodeids)
        == len(nodes_thresholds)
        == len(nodes_featureids)
    )

    # Weight could be a float or a dictionary of class labels weights
    weights: dict = {}
    if node.op_type == "TreeEnsembleClassifier":
        weights = typing.cast(
            dict[tuple[int, int], dict[typing.Union[str, int], float]], weights
        )
        # Weights for classifier, in this case the weights are per-class
        class_nodeids = typing.cast(list[int], translator._attributes["class_nodeids"])
        class_treeids = typing.cast(list[int], translator._attributes["class_treeids"])
        class_weights = typing.cast(
            list[float], translator._attributes["class_weights"]
        )
        weights_classid = typing.cast(list[int], translator._attributes["class_ids"])
        assert (
            len(class_treeids)
            == len(class_nodeids)
            == len(class_weights)
            == len(weights_classid)
        )
        classlabels = typing.cast(
            typing.Optional[list[typing.Union[str, int]]],
            translator._attributes.get("classlabels_strings")
            or translator._attributes.get("classlabels_int64s"),
        )
        if not classlabels:
            raise ValueError("Missing class labels when building tree")

        for tree_id, node_id, weight, weight_classid in zip(
            class_treeids, class_nodeids, class_weights, weights_classid
        ):
            node_weights = typing.cast(
                dict[typing.Union[str, int], float],
                weights.setdefault((tree_id, node_id), {}),
            )
            node_weights[classlabels[weight_classid]] = weight

    elif node.op_type == "TreeEnsembleRegressor":
        # Weights for the regressor, in this case leaf nodes have only 1 weight
        weights = typing.cast(dict[tuple[int, int], float], weights)
        target_weights = typing.cast(
            list[float], translator._attributes["target_weights"]
        )
        target_nodeids = typing.cast(
            list[int], translator._attributes["target_nodeids"]
        )
        target_treeids = typing.cast(
            list[int], translator._attributes["target_treeids"]
        )
        assert len(target_treeids) == len(target_nodeids) == len(target_weights)
        for tree_id, node_id, weight in zip(
            target_treeids, target_nodeids, target_weights
        ):
            weights[(tree_id, node_id)] = weight
    else:
        raise NotImplementedError(f"Unsupported tree node type: {node.op_type}")

    # Create all nodes for the trees
    trees: dict[int, dict[int, dict]] = {}
    for (
        tree_id,
        node_id,
        mode,
        true_id,
        false_id,
        threshold,
        feature_id,
        missing_tracks_true,
    ) in zip(
        nodes_treeids,
        nodes_nodeids,
        nodes_modes,
        nodes_truenodeids,
        nodes_falsenodeids,
        nodes_thresholds,
        nodes_featureids,
        nodes_missing_value_tracks_true,
    ):
        if tree_id not in trees:
            trees[tree_id] = {}

        node_dict = {
            "id": (tree_id, node_id),
            "mode": mode,
            "feature_id": feature_id,
            "missing_tracks_true": bool(missing_tracks_true),
        }
        if mode == "LEAF":
            node_dict["weight"] = weights[(tree_id, node_id)]
        else:
            node_dict["treshold"] = threshold

        trees[tree_id][node_id] = node_dict

    # Link nodes creating a tree structure
    for tree_id, node_id, true_id, false_id in zip(
        nodes_treeids,
        nodes_nodeids,
        nodes_truenodeids,
        nodes_falsenodeids,
    ):
        if node_id in trees[tree_id]:
            node_dict = trees[tree_id][node_id]
            if node_dict["mode"] == "LEAF":
                # Leaf nodes have no true or false branches
                # In the end they are leaves so they don't have branches
                continue
            if true_id in trees[tree_id]:
                node_dict["true"] = trees[tree_id][true_id]
            if false_id in trees[tree_id]:
                node_dict["false"] = trees[tree_id][false_id]

    return {tree_id: trees[tree_id][0] for tree_id in trees}
