import numpy as np
import onnx
import onnx.helper
import onnx.numpy_helper
import pytest

from orbital._utils.onnx import get_initializer_data


@pytest.mark.parametrize(
    "tensor, expected",
    [
        (
            onnx.helper.make_tensor("t", onnx.TensorProto.STRING, [2], [b"a", b"b"]),
            ["a", "b"],
        ),
        (onnx.helper.make_tensor("t", onnx.TensorProto.STRING, [], [b"a"]), "a"),
        (
            onnx.numpy_helper.from_array(np.array([1.5, 2.5], dtype=np.float32), "t"),
            [1.5, 2.5],
        ),
        (
            onnx.helper.make_tensor("t", onnx.TensorProto.FLOAT16, [2], [1.5, -2.0]),
            [1.5, -2.0],
        ),
        (
            onnx.helper.make_tensor("t", onnx.TensorProto.BOOL, [2], [True, False]),
            [True, False],
        ),
        (onnx.helper.make_tensor("t", onnx.TensorProto.INT64, [2], [3, 4]), [3, 4]),
        (onnx.helper.make_tensor("t", onnx.TensorProto.FLOAT, [], [2.5]), 2.5),
        (onnx.helper.make_tensor("t", onnx.TensorProto.FLOAT, [1], [2.5]), [2.5]),
    ],
    ids=[
        "string",
        "string-scalar",
        "raw-data-float",
        "float16",
        "bool",
        "int64",
        "scalar",
        "single-value-vector",
    ],
)
def test_get_initializer_data(tensor, expected):
    result = get_initializer_data(tensor)

    assert result == expected
    assert type(result) is type(expected)
    if isinstance(expected, list):
        assert [type(v) for v in result] == [type(v) for v in expected]
