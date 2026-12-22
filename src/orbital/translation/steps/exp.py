"""Implementation of the Exp operator."""

import ibis

from ..translator import Translator
from ..variables import NumericVariablesGroup, ValueVariablesGroup, VariablesGroup


class ExpTranslator(Translator):
    """Processes an Exp node and updates the variables with the output expression.

    The operation computes the elementwise exponential of the input::

        Exp(x) = e^x

    When the input is a column group, the exponential is computed
    independently for each column in the group.
    """

    def process(self) -> None:
        """Performs the translation and set the output variable."""
        # https://onnx.ai/onnx/operators/onnx__Exp.html
        data = self._variables.consume(self._inputs[0])
        if isinstance(data, VariablesGroup):
            data = NumericVariablesGroup(data)
            self.set_output(
                ValueVariablesGroup(
                    {
                        name: self._optimizer.fold_operations(value.exp())
                        for name, value in data.items()
                    }
                )
            )
        elif isinstance(data, ibis.expr.types.NumericValue):
            self.set_output(self._optimizer.fold_operations(data.exp()))
        else:
            raise ValueError(
                "Exp: The first operand must be a numeric column or a column group of numerics."
            )
