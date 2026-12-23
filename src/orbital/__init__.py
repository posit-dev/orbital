"""orbital, translate ML pipelines into SQL queries

orbital is a library for translating **scikit-learn** pipelines,
**PyTorch** feed-forward neural networks and **XGBoost** tree models
into **SQL queries** and **Ibis expressions**.

It provides a way to execute machine learning models on databases without
the need for a python runtime environment.
"""

from .ast import parse_pipeline, parse_pytorch_model, parse_xgboost_model
from .sql import export_sql
from .translate import ResultsProjection, translate

__all__ = [
    "parse_pipeline",
    "parse_pytorch_model",
    "parse_xgboost_model",
    "translate",
    "export_sql",
    "ResultsProjection",
]
