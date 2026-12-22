"""Parse scikit-learn pipelines through skl2onnx."""

import sys
import typing

import onnx as _onnx
import skl2onnx
import skl2onnx.common.data_types as _sl2o_types
import skl2onnx.convert
import sklearn.base
import sklearn.pipeline
from skl2onnx.common.shape_calculator import (
    calculate_linear_classifier_output_shapes,
    calculate_linear_regressor_output_shapes,
)

from .ast import EnsureConcatenatedInputs
from .types import (
    BooleanColumnType,
    DoubleColumnType,
    FeaturesTypes,
    StringColumnType,
)

TENSOR_TYPES: dict[int, type[_sl2o_types.DataType]] = {
    _onnx.TensorProto.FLOAT: _sl2o_types.FloatTensorType,
    _onnx.TensorProto.FLOAT16: _sl2o_types.Float16TensorType,
    _onnx.TensorProto.DOUBLE: _sl2o_types.DoubleTensorType,
    _onnx.TensorProto.STRING: _sl2o_types.StringTensorType,
    _onnx.TensorProto.INT64: _sl2o_types.Int64TensorType,
    _onnx.TensorProto.UINT64: _sl2o_types.UInt64TensorType,
    _onnx.TensorProto.INT32: _sl2o_types.Int32TensorType,
    _onnx.TensorProto.UINT32: _sl2o_types.UInt32TensorType,
    _onnx.TensorProto.INT16: _sl2o_types.Int16TensorType,
    _onnx.TensorProto.UINT16: _sl2o_types.UInt16TensorType,
    _onnx.TensorProto.INT8: _sl2o_types.Int8TensorType,
    _onnx.TensorProto.UINT8: _sl2o_types.UInt8TensorType,
    _onnx.TensorProto.BOOL: _sl2o_types.BooleanTensorType,
}
"""skl2onnx tensor type for each ONNX TensorProto element type."""


def parse_pipeline(
    pipeline: sklearn.pipeline.Pipeline, features: FeaturesTypes
) -> _onnx.ModelProto:
    """Convert a scikit-learn pipeline into an ONNX model.

    :param pipeline: The fitted scikit-learn pipeline to parse
    :param features: Mapping of the non passthrough column names to their [orbital.types.ColumnType][] objects
    """
    # A pipeline can only hold an XGBoost estimator once xgboost is imported,
    # pipelines without one must work without it being installed.
    if "xgboost" in sys.modules:
        _prepare_xgboost(pipeline, features)

    # Check if pipeline starts with a model (which expects concatenated input)
    concatenated_inputs = EnsureConcatenatedInputs(features)
    requires_input_vector = pipeline_requires_input_vector(pipeline, features)

    if requires_input_vector:
        # Models expect a single feature vector "input", so we need to adapt the user
        # features to a single concatenated input tensor.
        # Later, we'll inject a concat operation to ensure the SQL query does work
        # with individual columns.
        uniform_type = concatenated_inputs.uniform_type()
        initial_types = [
            (
                "input",
                TENSOR_TYPES[uniform_type._onnx_elem_type]([None, len(features)]),
            )
        ]
    else:
        initial_types = [
            (fname, TENSOR_TYPES[ftype._onnx_elem_type]([None, 1]))
            for fname, ftype in features.items()
        ]

    onnx_model = typing.cast(
        _onnx.ModelProto,
        skl2onnx.to_onnx(pipeline, initial_types=initial_types),  # type: ignore[arg-type]
    )

    if requires_input_vector:
        # Inject concat operation to create the "input" tensor when necessary.
        onnx_model = concatenated_inputs.inject_concat_step(onnx_model)

    return onnx_model


def pipeline_requires_input_vector(
    pipeline: sklearn.pipeline.Pipeline, features: FeaturesTypes
) -> bool:
    """Determine if pipeline requires concatenated inputs by testing operator compatibility.

    This directly tests whether the first operator in the pipeline can handle
    individual feature inputs by calling `infer_types`. If it fails, the operator
    requires concatenated inputs.

    Returns True if the pipeline requires concatenated inputs, False otherwise.

    :param pipeline: The scikit-learn pipeline to analyze
    :param features: Mapping of column names to their [orbital.types.ColumnType][] objects
    """
    individual_types = [
        (fname, TENSOR_TYPES[ftype._onnx_elem_type]([None, 1]))
        for fname, ftype in features.items()
    ]

    topology = skl2onnx.convert.parse_sklearn_model(
        pipeline, initial_types=individual_types
    )

    if len(features) <= 1:
        # The user provided only one feature, no need for concatenation
        return False

    # Get the first operator in the topology
    first_operator = next(topology.unordered_operator_iterator(), None)
    if not first_operator:
        return False

    # Test if the operator can handle the individual inputs we provided
    try:
        first_operator.infer_types()
        # If infer_types() succeeds, the operator accepts the inputs the user provided
        return False
    except RuntimeError as err:
        if "at most 1 input" in str(err):
            # If infer_types() fails with "at most 1 input", the operator needs concatenated inputs
            # This is the best we can do as SKL2ONNX doesn't tell us how many inputs it expects.
            # And the `check_input_and_output_numbers` function always throws a RuntimeError
            return True
        return False


def _prepare_xgboost(
    pipeline: sklearn.base.BaseEstimator, features: FeaturesTypes
) -> None:
    """Reject pipelines with XGBoost estimators that cannot be converted faithfully, and make skl2onnx convert the others.

    XGBoost estimators are supported as the last top-level step of a pipeline,
    or as the whole model.

    :param pipeline: The fitted scikit-learn pipeline, or estimator, to parse
    :param features: Mapping of the non passthrough column names to their [orbital.types.ColumnType][] objects
    """
    import xgboost

    from . import _xgboost

    # An estimator without steps is a model with no preprocessing.
    *preprocessing_steps, (_, model) = getattr(pipeline, "steps", [("model", pipeline)])

    if any(
        isinstance(value, xgboost.XGBModel) and value is not model
        for value in pipeline.get_params(deep=True).values()  # type: ignore[attr-defined]
    ):
        raise NotImplementedError(
            "XGBoost estimators are only supported as the last step of a pipeline, "
            "not nested in other estimators."
        )

    if not isinstance(model, xgboost.XGBModel):
        return

    if not preprocessing_steps:
        _xgboost.check_input_features(model, features)
    # SQL runs the preprocessing in the precision of the columns, while
    # scikit-learn does it in the precision of the data: float64 for float64
    # and integer data, float32 for float32 data.
    # Splits sit exactly on training values, so any rounding changes branches.
    elif not all(
        isinstance(ftype, (DoubleColumnType, StringColumnType, BooleanColumnType))
        for ftype in features.values()
    ):
        raise ValueError(
            "Numeric features that go through preprocessing steps before an XGBoost "
            "model must be DoubleColumnType, even for REAL or integer columns. The "
            "SQL then matches predict() on float64 data, so convert float32 columns "
            "with astype('float64') to get the same predictions in Python."
        )

    def outputs_sparse(step: typing.Any) -> bool:
        if isinstance(step, sklearn.pipeline.Pipeline):
            return any(outputs_sparse(inner) for _, inner in step.steps)
        if isinstance(step, sklearn.pipeline.FeatureUnion):
            return any(outputs_sparse(inner) for _, inner in step.transformer_list)
        return bool(
            getattr(step, "sparse_output_", False)
            or getattr(step, "sparse_output", False)
        )

    for name, step in preprocessing_steps:
        # XGBoost treats the entries missing from a sparse matrix as missing
        # values, while SQL sees them as zeros.
        if outputs_sparse(step):
            raise NotImplementedError(
                f"Step {name!r} outputs a sparse matrix, which XGBoost reads differently "
                "from SQL. Use sparse_output=False (or sparse_threshold=0 for a "
                "ColumnTransformer) and fit the pipeline again."
            )

    def convert(scope: typing.Any, operator: typing.Any, container: typing.Any) -> None:
        for node in _xgboost.tree_ensemble_nodes(
            operator.raw_operator,
            operator.inputs[0].full_name,
            [output.full_name for output in operator.outputs],
        ):
            container.add_node(
                node.op_type,
                list(node.input),
                list(node.output),
                op_domain=node.domain,
                # ai.onnx.ml nodes are version 1, 13 is the latest of Sigmoid and Exp.
                op_version=1 if node.domain else 13,
                name=scope.get_unique_operator_name(node.op_type),
                **{
                    attribute.name: _onnx.helper.get_attribute_value(attribute)
                    for attribute in node.attribute
                },
            )

    # XGBRanker is registered so that it is refused with a clear error.
    for estimator in (
        xgboost.XGBRegressor,
        xgboost.XGBRFRegressor,
        xgboost.XGBRanker,
    ):
        skl2onnx.update_registered_converter(
            estimator,
            f"Orbital{estimator.__name__}",
            calculate_linear_regressor_output_shapes,
            convert,
        )
    for estimator in (xgboost.XGBClassifier, xgboost.XGBRFClassifier):
        skl2onnx.update_registered_converter(
            estimator,
            f"Orbital{estimator.__name__}",
            calculate_linear_classifier_output_shapes,
            convert,
            options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
        )
