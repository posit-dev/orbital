"""Translate a scikit-learn pipeline with an XGBoost classifier into SQL.

A multiclass XGBClassifier follows a StandardScaler in a scikit-learn
pipeline, and the pipeline is converted to a SQL query that computes the
same labels and probabilities directly inside the database.

This example requires XGBoost and scikit-learn: pip install orbital[xgboost,sklearn]
"""

import logging
import os

import ibis
import numpy as np
from sklearn.datasets import load_iris
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import orbital
import orbital.types

PRINT_SQL = int(os.environ.get("PRINT_SQL", "0"))
ASSERT = int(os.environ.get("ASSERT", "0"))
PREDICT_WITH_LIBRARY = int(os.environ.get("PREDICT_WITH_LIBRARY", "1")) or ASSERT
BACKEND = os.environ.get("BACKEND", "duckdb").lower()

if BACKEND not in {"duckdb", "sqlite"}:
    raise ValueError(f"Unsupported backend {BACKEND!r}")


logging.basicConfig(level=logging.INFO)
logging.getLogger("orbital").setLevel(logging.INFO)  # Set DEBUG to see translation process.

iris = load_iris(as_frame=True)
X = iris.data
# SQL column names cannot contain spaces or parentheses.
X.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
y = iris.target

model = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("classifier", XGBClassifier(n_estimators=20, max_depth=3)),
    ]
)
model.fit(X, y)

# Prepare the inputs outside the benchmarked function.
# Preprocessing steps before XGBoost need double columns, which also work for REAL and integer ones.
# The SQL matches predict() on float64 data, convert float32 numeric columns before predicting.
features = {name: orbital.types.DoubleColumnType() for name in X.columns}
data_sample = X.iloc[::30]
con = {
    "sqlite": lambda: ibis.sqlite.connect(":memory:"),
    "duckdb": lambda: ibis.duckdb.connect(),
}[BACKEND]()
if PRINT_SQL:
    con.create_table("DATA_TABLE", obj=data_sample)


def translate_to_orbital():
    orbital_pipeline = orbital.parse_pipeline(model, features=features)
    print(orbital_pipeline)
    ibis_table = ibis.memtable(data_sample).alias("DATA_TABLE")
    ibis_expression = orbital.translate(ibis_table, orbital_pipeline)
    return orbital_pipeline, ibis_expression


orbital_pipeline, ibis_expression = translate_to_orbital()


def main():
    if PRINT_SQL:
        sql = orbital.export_sql("DATA_TABLE", orbital_pipeline, dialect=BACKEND)
        print(f"\nGenerated Query for {BACKEND.upper()}:")
        print(sql)
        print("\nPrediction with SQL")
        print(con.raw_sql(sql).fetchall())

    if PREDICT_WITH_LIBRARY:
        print("\nPrediction with XGBoost")
        labels = model.predict(data_sample)
        probabilities = model.predict_proba(data_sample)
        print(f"Predictions: {labels}")
        print(f"Probabilities: {probabilities}")

    print("\nPrediction with Ibis")
    ibis_result = con.execute(ibis_expression)
    print(ibis_result)

    if ASSERT:
        assert np.array_equal(labels, ibis_result["output_label"]), (
            "Predictions do not match!"
        )
        ibis_probabilities = ibis_result[
            [f"output_probability.{label}" for label in model.classes_]
        ].to_numpy()
        assert np.allclose(probabilities, ibis_probabilities, atol=1e-5), (
            "Probabilities do not match!"
        )
        print("\nPredictions match!")


if __name__ == "__main__":
    main()
