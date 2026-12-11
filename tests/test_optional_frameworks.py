"""The framework-specific entry points point to the extra when the framework is missing."""

import builtins
import sys

import pytest

import orbital


def _block_module(monkeypatch, module, error):
    """Make importing ``module`` raise ``error`` and force the lazy sklearn import to re-run."""
    real_import = builtins.__import__

    def block_module(name, *args, **kwargs):
        if name.split(".")[0] == module:
            raise error
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_module)
    # Force the lazy import to re-run even if scikit-learn was already loaded.
    monkeypatch.delitem(sys.modules, "orbital._sklearn", raising=False)
    monkeypatch.delattr(orbital, "_sklearn", raising=False)


@pytest.mark.parametrize("module", ["sklearn", "skl2onnx"])
def test_parse_pipeline_without_sklearn(monkeypatch, module):
    """A clear error suggests the sklearn extra when scikit-learn or skl2onnx is missing."""
    _block_module(
        monkeypatch,
        module,
        ModuleNotFoundError(f"No module named '{module}'", name=module),
    )
    with pytest.raises(ImportError, match=r"orbital\[sklearn\]"):
        orbital.parse_pipeline(None, {})


@pytest.mark.parametrize(
    "error",
    [
        ImportError("cannot import name 'PassiveAggressiveClassifier'"),
        ModuleNotFoundError("No module named 'scipy'", name="scipy"),
    ],
)
def test_parse_pipeline_with_broken_sklearn(monkeypatch, error):
    """An installed but failing framework surfaces its own error, not the install hint."""
    _block_module(monkeypatch, "skl2onnx", error)
    with pytest.raises(ImportError) as exc:
        orbital.parse_pipeline(None, {})
    assert exc.value is error
