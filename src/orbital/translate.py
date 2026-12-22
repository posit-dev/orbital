"""Translate a pipeline into an Ibis expression."""

import logging
import typing

import ibis

from .ast import ParsedPipeline
from .translation.optimizer import Optimizer
from .translation.options import TranslationOptions
from .translation.steps.abs import AbsTranslator
from .translation.steps.add import AddTranslator
from .translation.steps.argmax import ArgMaxTranslator
from .translation.steps.arrayfeatureextractor import ArrayFeatureExtractorTranslator
from .translation.steps.cast import CastLikeTranslator, CastTranslator
from .translation.steps.concat import ConcatTranslator, FeatureVectorizerTranslator
from .translation.steps.div import DivTranslator
from .translation.steps.exp import ExpTranslator
from .translation.steps.gather import GatherTranslator
from .translation.steps.identity import IdentityTranslator
from .translation.steps.imputer import ImputerTranslator
from .translation.steps.labelencoder import LabelEncoderTranslator
from .translation.steps.linearclass import LinearClassifierTranslator
from .translation.steps.linearreg import LinearRegressorTranslator
from .translation.steps.matmul import MatMulTranslator
from .translation.steps.mul import MulTranslator
from .translation.steps.nn import (
    GemmTranslator,
    ReLUTranslator,
    SigmoidTranslator,
    TanhTranslator,
)
from .translation.steps.onehotencoder import OneHotEncoderTranslator
from .translation.steps.reducesum import ReduceSumTranslator
from .translation.steps.reshape import ReshapeTranslator
from .translation.steps.scaler import ScalerTranslator
from .translation.steps.softmax import SoftmaxTranslator
from .translation.steps.sub import SubTranslator
from .translation.steps.trees import (
    TreeEnsembleClassifierTranslator,
    TreeEnsembleRegressorTranslator,
)
from .translation.steps.where import WhereTranslator
from .translation.steps.zipmap import ZipMapTranslator
from .translation.translator import Translator
from .translation.variables import GraphVariables

# This is a mapping of ONNX operations to their respective translators
# It could be implemented via some form of autodiscovery and
# registration, but explicit mapping avoids effects at a distance and
# makes it easier to understand the translation process.
TRANSLATORS: dict[str, type[Translator]] = {
    "Abs": AbsTranslator,
    "Cast": CastTranslator,
    "CastLike": CastLikeTranslator,
    "Concat": ConcatTranslator,
    "FeatureVectorizer": FeatureVectorizerTranslator,
    "Sub": SubTranslator,
    "MatMul": MatMulTranslator,
    "Add": AddTranslator,
    "Div": DivTranslator,
    "Exp": ExpTranslator,
    "Gemm": GemmTranslator,
    "Mul": MulTranslator,
    "ReduceSum": ReduceSumTranslator,
    "Relu": ReLUTranslator,
    "Reshape": ReshapeTranslator,
    "Scaler": ScalerTranslator,
    "Sigmoid": SigmoidTranslator,
    "Tanh": TanhTranslator,
    "Gather": GatherTranslator,
    "ArrayFeatureExtractor": ArrayFeatureExtractorTranslator,
    "Identity": IdentityTranslator,
    "Imputer": ImputerTranslator,
    "LabelEncoder": LabelEncoderTranslator,
    "OneHotEncoder": OneHotEncoderTranslator,
    "Where": WhereTranslator,
    "ZipMap": ZipMapTranslator,
    "ArgMax": ArgMaxTranslator,
    "Softmax": SoftmaxTranslator,
    "TreeEnsembleClassifier": TreeEnsembleClassifierTranslator,
    "TreeEnsembleRegressor": TreeEnsembleRegressorTranslator,
    "LinearRegressor": LinearRegressorTranslator,
    "LinearClassifier": LinearClassifierTranslator,
}

log = logging.getLogger(__name__)

# This is primarily for development purposes.
# It's disabled by default because it implies
# a significant cost of executing queries on each step.
LOG_DATA = False
LOG_SQL = False


class ResultsProjection:
    """Projection of the results of the pipeline.

    This class is used to select the columns to be returned
    from the pipeline. It can be used to select specific
    columns to include in the final result set and rename them.

    It can also be used to skip the select step of columns
    from the pipeline.

    You can use the `omit` method to skip the projection
    step entirely.
    """

    def __init__(
        self,
        select: typing.Optional[list[str]] = None,
        *,
        rename: typing.Optional[typing.Mapping[str, str]] = None,
    ) -> None:
        """Create the final column projection.

        :param select: A list of additional columns to be selected from the pipeline.
        :param rename: Mapping from current column names to new names. Keys must
            name a pipeline result or a column included in ``select``. Use the
            full name for grouped outputs, such as ``output_probability.0``.
        """
        self._select = select or []
        self._rename = dict(rename) if rename is not None else {}
        self._omit = False

    @classmethod
    def omit(cls) -> "ResultsProjection":
        """Create a projection that skips projection phase entirely."""
        projection = cls()
        projection._omit = True
        return projection

    def _apply(self, table: ibis.Table, results: typing.Iterable[str]) -> ibis.Table:
        if self._omit:
            return table

        columns = [*results, *self._select]
        unselected = self._rename.keys() - set(columns)
        if unselected:
            names = ", ".join(sorted(unselected))
            raise ValueError(
                f"Cannot rename unselected columns: {names}. "
                f"Available columns: {', '.join(columns)}"
            )

        return table.select(
            *(table[name].name(self._rename.get(name, name)) for name in columns)
        )


def translate(
    table: ibis.Table,
    pipeline: ParsedPipeline,
    projection: ResultsProjection = ResultsProjection(),
    *,
    allow_text_tensors: bool = False,
    separate_trees: bool = False,
) -> ibis.Table:
    """Translate a pipeline into an Ibis expression.

    Converts the provided ``orbital.ast.ParsedPipeline`` into an Ibis
    expression that reproduces the same transformations. The expression can be
    executed directly or further composed before exporting to SQL.

    :param table: Source ibis table used as the translation input.
    :param pipeline: Parsed pipeline to be translated.
    :param projection: Optional result projection helper.
    :param allow_text_tensors: When ``False`` (default) skip ONNX casts that
        promote numeric/bool tensors to strings solely to coexist with
        passthrough text features. Set to ``True`` to preserve the casts
        exactly as exported.
    :param separate_trees: When ``True`` materialise each tree in an ensemble
        as its own SQL column before summing. Columnar engines such as DuckDB
        can evaluate the per-tree columns in parallel; row-oriented engines
        see no difference. Defaults to ``False``.
    """
    optimizer = Optimizer(enabled=True)
    options = TranslationOptions(
        allow_text_tensors=allow_text_tensors,
        separate_trees=separate_trees,
    )
    features = {colname: table[colname] for colname in table.columns}
    variables = GraphVariables(features, pipeline._model.graph)
    nodes = list(pipeline._model.graph.node)
    for node in nodes:
        op_type = node.op_type
        if op_type not in TRANSLATORS:
            raise NotImplementedError(f"Translation for {op_type} not implemented")
        translator = TRANSLATORS[op_type](table, node, variables, optimizer, options)  # type: ignore[abstract]
        _log_debug_start(translator, variables)
        translator.process()
        optimizer.preserve_referenced_outputs(translator, variables)
        table = translator.mutated_table  # Translator might return a new table.
        _log_debug_end(translator, variables)
    return _projection_results(table, variables, projection)


def _projection_results(
    table: ibis.Table,
    variables: GraphVariables,
    projection: ResultsProjection = ResultsProjection(),
) -> ibis.Table:
    # As we pop out the variables as we use them
    # the remaining ones are the values resulting from all
    # graph branches.
    final_projections: dict[str, typing.Any] = {}
    for key, value in variables.remaining().items():
        if isinstance(value, dict):
            for field in value:
                colkey = key + "." + field
                colvalue = value[field]
                if isinstance(colvalue, ibis.expr.types.StructColumn):
                    raise NotImplementedError(f"StructColumn not supported: {colvalue}")
                final_projections[colkey] = colvalue
        else:
            final_projections[key] = value
    query = table.mutate(**final_projections)
    return projection._apply(query, final_projections)


def _log_debug_start(translator: Translator, variables: GraphVariables) -> None:
    debug_inputs = {}
    node = translator._node
    for inp in translator._inputs:
        value: typing.Any = None
        if (feature_value := translator._variables.peek_variable(inp)) is not None:
            value = type(feature_value)
        elif (
            initializer := translator._variables.get_initializer_value(inp)
        ) is not None:
            value = initializer
        else:
            raise ValueError(
                f"Unknow input: {inp} for node {node.name}({translator.__class__.__name__})"
            )
        debug_inputs[inp] = value
    log.debug(
        f"Node: {node.name}, Op: {node.op_type}, Attributes: {translator._attributes}, Inputs: {debug_inputs}"
    )
    if LOG_DATA:
        print("Input Data", flush=True)
        print(
            _projection_results(translator.mutated_table, variables).execute(),
            flush=True,
        )
        print("", flush=True)


def _log_debug_end(translator: Translator, variables: GraphVariables) -> None:
    variables = translator._variables
    output_vars = {
        name: type(variables.peek_variable(name)) for name in translator.outputs
    }
    log.debug(
        f"\tOutput: {output_vars} TOTAL: {variables.nested_len()}/{len(variables)}"
    )

    if LOG_DATA:
        print("\tOutput Data", flush=True)
        print(
            _projection_results(translator.mutated_table, variables).execute(),
            flush=True,
        )
        print("", flush=True)
    if LOG_SQL:
        print("\tSQL Expressions", flush=True)
        print(
            ibis.duckdb.connect().compile(
                (_projection_results(translator.mutated_table, variables))
            ),
            flush=True,
        )
