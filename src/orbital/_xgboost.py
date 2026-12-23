"""Parse XGBoost tree models by converting them to ONNX tree ensembles."""

import json
import math

import numpy as np
import onnx as _onnx
import xgboost

from .ast import EnsureConcatenatedInputs
from .types import FeaturesTypes

# The objectives orbital translates. A regressor prediction is its summed
# margin, or a function of it computed by the Sigmoid or Exp node named here.
REGRESSOR_LINKS: dict[str, str | None] = {
    "reg:squarederror": None,
    "reg:absoluteerror": None,
    "reg:quantileerror": None,
    "reg:logistic": "Sigmoid",
    "count:poisson": "Exp",
    "reg:gamma": "Exp",
    "reg:tweedie": "Exp",
}
CLASSIFIER_OBJECTIVES = {"binary:logistic", "multi:softprob", "multi:softmax"}


def parse_xgboost_model(
    model: xgboost.Booster | xgboost.XGBModel, features: FeaturesTypes
) -> _onnx.ModelProto:
    """Convert an XGBoost model into an ONNX model.

    :param model: The trained ``xgboost.Booster`` or scikit-learn style XGBoost estimator
    :param features: Mapping of the non passthrough column names to their [orbital.types.ColumnType][] objects
    """
    concatenated_inputs = EnsureConcatenatedInputs(features)
    # The trees consume a single input tensor, so mixed feature
    # types cannot be concatenated. Raises a clear error on mixed types.
    input_type = concatenated_inputs.uniform_type()
    nodes = tree_ensemble_nodes(model, "input")
    # After the nodes, so that an unsupported model is reported before its features.
    check_input_features(model, features)
    outputs = [
        # Class labels are the only integer output.
        _onnx.helper.make_tensor_value_info(
            name,
            _onnx.TensorProto.INT64
            if name == "output_label"
            else _onnx.TensorProto.FLOAT,
            None,
        )
        for name in nodes[-1].output
    ]
    graph = _onnx.helper.make_graph(
        nodes,
        "xgboost",
        [
            _onnx.helper.make_tensor_value_info(
                "input", input_type._onnx_elem_type, [None, len(features)]
            )
        ],
        outputs,
    )
    onnx_model = _onnx.helper.make_model(
        graph,
        opset_imports=[
            _onnx.helper.make_opsetid("", 18),
            _onnx.helper.make_opsetid("ai.onnx.ml", 1),
        ],
    )

    # The trees expect a single concatenated tensor, while SQL provides
    # individual columns. Inject a Concat step to bridge the two.
    return concatenated_inputs.inject_concat_step(onnx_model)


def check_input_features(
    model: xgboost.Booster | xgboost.XGBModel, features: FeaturesTypes
) -> None:
    """Check that the features are the columns the model was trained on.

    The trees refer to features by position, so a different order of
    columns would silently return wrong predictions.

    :param model: The trained ``xgboost.Booster`` or scikit-learn style XGBoost estimator
    :param features: Mapping of the non passthrough column names to their [orbital.types.ColumnType][] objects
    """
    booster = model if isinstance(model, xgboost.Booster) else model.get_booster()
    if booster.num_features() != len(features):
        raise ValueError(
            f"The XGBoost model was trained on {booster.num_features()} features, "
            f"but {len(features)} were provided."
        )
    # Orbital forbids '.' in feature names, so such columns are provided with '_'.
    trained_names = [name.replace(".", "_") for name in booster.feature_names or ()]
    if trained_names and trained_names != list(features):
        raise ValueError(
            f"The features must be the columns the XGBoost model was trained on, in the same order. "
            f"Trained on: {', '.join(trained_names)}. Provided: {', '.join(features)}."
        )


def tree_ensemble_nodes(
    model: xgboost.Booster | xgboost.XGBModel,
    input_name: str,
    output_names: list[str] | None = None,
) -> list[_onnx.NodeProto]:
    """Convert an XGBoost model into the ONNX nodes that compute its predictions.

    A classifier has a label and a probabilities output, a regressor
    a single prediction. Without explicit names they are called like the
    outputs of scikit-learn pipelines.

    A ``xgboost.Booster`` predicts with all its trees, even after early stopping.
    Estimators only predict with the trees up to the best iteration.

    :param model: The trained ``xgboost.Booster`` or scikit-learn style XGBoost estimator
    :param input_name: Name of the tensor holding the features, one per column
    :param output_names: Names of the outputs of the model
    """
    # Estimators and boosters both predict through a booster, this
    # resolves what is specific to each of them.
    is_classifier: bool | None = None
    best_iteration = None
    if isinstance(model, xgboost.Booster):
        booster = model
    elif isinstance(model, (xgboost.XGBRegressor, xgboost.XGBClassifier)):
        if not math.isnan(model.missing):
            raise NotImplementedError(
                f"missing={model.missing} is not supported, SQL can only "
                "treat NULL as missing. Train with the default missing=nan."
            )
        booster = model.get_booster()
        best_iteration = booster.attr("best_iteration")
        is_classifier = isinstance(model, xgboost.XGBClassifier)
    else:
        raise NotImplementedError(
            f"{type(model).__name__} is not supported, orbital only handles "
            "XGBRegressor, XGBClassifier, XGBRFRegressor, XGBRFClassifier and Booster."
        )

    learner = json.loads(booster.save_raw("json"))["learner"]
    objective = learner["objective"]["name"]
    model_params = learner["learner_model_param"]
    gradient_booster = learner["gradient_booster"]

    if is_classifier is None:
        is_classifier = objective in CLASSIFIER_OBJECTIVES
    if objective not in (CLASSIFIER_OBJECTIVES if is_classifier else REGRESSOR_LINKS):
        raise NotImplementedError(
            f"objective={objective!r} is not supported, orbital only handles "
            f"{', '.join(sorted(CLASSIFIER_OBJECTIVES if is_classifier else REGRESSOR_LINKS))}."
        )
    if gradient_booster["name"] == "gblinear":
        raise NotImplementedError(
            'booster="gblinear" is not supported, orbital only handles '
            'tree boosters. Train with booster="gbtree".'
        )
    if int(model_params["num_target"]) > 1:
        raise NotImplementedError(
            "Models with multiple targets (multi-output, multi-label or "
            "multi-quantile) are not supported. Train one model per target."
        )
    if "c" in learner["feature_types"]:
        raise NotImplementedError(
            "Categorical features (enable_categorical) are not supported. "
            "Encode them as numeric columns."
        )

    # Dart boosters nest their trees under "gbtree" in early 3.x releases.
    tree_model = gradient_booster.get("gbtree", gradient_booster)["model"]
    trees = tree_model["trees"]
    if any(int(tree["tree_param"]["size_leaf_vector"]) > 1 for tree in trees):
        raise NotImplementedError(
            'multi_strategy="multi_output_tree" is not supported. '
            'Train with multi_strategy="one_output_per_tree".'
        )
    # Only dart has per-tree weights, which scale the votes of each tree.
    tree_weights = (
        tree_model.get("weight_drop")
        or gradient_booster.get("weight_drop")
        or [1.0] * len(trees)
    )

    # The rounds after the best iteration are only dropped here, as slicing
    # a booster that is not made of trees fails with an obscure error.
    if best_iteration is not None:
        trees = trees[: tree_model["iteration_indptr"][int(best_iteration) + 1]]

    branches = []
    leaves = []
    # Truncated to the kept trees, as the other per-tree lists are longer.
    for tree_id, (tree, class_id, tree_weight) in enumerate(
        zip(trees, tree_model["tree_info"], tree_weights)
    ):
        pending = [0]
        while pending:
            node_id = pending.pop()
            true_id = tree["left_children"][node_id]
            false_id = tree["right_children"][node_id]
            if true_id == -1:
                branches.append(
                    {
                        "treeids": tree_id,
                        "nodeids": node_id,
                        "modes": "LEAF",
                        "featureids": 0,
                        "values": 0.0,
                        "truenodeids": 0,
                        "falsenodeids": 0,
                        "missing_value_tracks_true": 0,
                    }
                )
                # A leaf stores its value where a branch stores its threshold.
                leaves.append(
                    {
                        "treeids": tree_id,
                        "nodeids": node_id,
                        "ids": class_id,
                        "weights": tree["split_conditions"][node_id] * tree_weight,
                    }
                )
            else:
                pending += [false_id, true_id]
                branches.append(
                    {
                        "treeids": tree_id,
                        "nodeids": node_id,
                        # XGBoost goes to the left child when the feature is < threshold.
                        "modes": "BRANCH_LT",
                        "featureids": tree["split_indices"][node_id],
                        "values": tree["split_conditions"][node_id],
                        "truenodeids": true_id,
                        "falsenodeids": false_id,
                        "missing_value_tracks_true": int(tree["default_left"][node_id]),
                    }
                )

    # The trees add up margins on top of the base score, which is stored
    # in prediction space. It must be converted to the space of the margins.
    link = None if is_classifier else REGRESSOR_LINKS[objective]
    base_score = np.ravel(json.loads(model_params["base_score"]))
    if objective in ("binary:logistic", "reg:logistic"):
        base_score = np.log(base_score / (1 - base_score))
    elif link == "Exp":
        base_score = np.log(base_score)
    num_class = int(model_params["num_class"])
    # A single base score is shared by all the classes.
    base_values = np.resize(base_score, max(num_class, 1)).tolist()

    leaf_prefix = "class" if is_classifier else "target"
    attributes = {
        "base_values": base_values,
        **{f"nodes_{name}": [row[name] for row in branches] for name in branches[0]},
        **{
            f"{leaf_prefix}_{name}": [row[name] for row in leaves] for name in leaves[0]
        },
    }
    if is_classifier:
        # ONNX describes binary classification as one score for the second class.
        is_binary = num_class == 0
        return [
            _onnx.helper.make_node(
                "TreeEnsembleClassifier",
                [input_name],
                output_names or ["output_label", "output_probability"],
                domain="ai.onnx.ml",
                classlabels_int64s=list(range(2 if is_binary else num_class)),
                post_transform="LOGISTIC" if is_binary else "SOFTMAX",
                **attributes,
            )
        ]

    prediction = (output_names or ["variable"])[0]
    margin = f"{prediction}_margin" if link else prediction
    nodes = [
        _onnx.helper.make_node(
            "TreeEnsembleRegressor",
            [input_name],
            [margin],
            domain="ai.onnx.ml",
            n_targets=1,
            **attributes,
        )
    ]
    if link:
        nodes.append(_onnx.helper.make_node(link, [margin], [prediction]))
    return nodes
