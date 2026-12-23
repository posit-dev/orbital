"""Translate a natively trained XGBoost booster into SQL.

A retail demand model (price, promo flag, day of week, prior-week sales)
predicts the units sold. It is trained with ``xgboost.train`` on a Poisson
objective, as sales are counts, and converted to a SQL query that computes
the same predictions directly inside DuckDB.

This example requires XGBoost, not scikit-learn: pip install orbital[xgboost]
"""

import os

import ibis
import numpy as np
import pandas as pd
import xgboost as xgb

import orbital
import orbital.types

PRINT_SQL = int(os.environ.get("PRINT_SQL", "0"))
ASSERT = int(os.environ.get("ASSERT", "0"))
PREDICT_WITH_LIBRARY = int(os.environ.get("PREDICT_WITH_LIBRARY", "1")) or ASSERT

FEATURES = {
    "price": orbital.types.DoubleColumnType(),
    "promo": orbital.types.DoubleColumnType(),
    "day_of_week": orbital.types.DoubleColumnType(),
    "prior_week_sales": orbital.types.DoubleColumnType(),
}

rng = np.random.default_rng(42)

# Synthetic weekly sales: higher price reduces demand, promos and a strong
# prior week both increase it, weekends (day_of_week 5-6) taper it slightly.
num_samples = 1500
train_data = pd.DataFrame(
    {
        "price": rng.uniform(5, 50, num_samples),
        "promo": rng.binomial(1, 0.3, num_samples).astype(np.float64),
        "day_of_week": rng.integers(0, 7, num_samples).astype(np.float64),
        "prior_week_sales": rng.uniform(50, 500, num_samples),
    }
)
expected_sales = np.exp(
    3
    - 0.03 * train_data["price"]
    + 0.6 * train_data["promo"]
    - 0.05 * train_data["day_of_week"]
    + 0.004 * train_data["prior_week_sales"]
)
units_sold = rng.poisson(expected_sales)

# The Poisson objective makes XGBoost predict exp(sum of trees + base score).
booster = xgb.train(
    {"objective": "count:poisson", "max_depth": 4, "eta": 0.2},
    xgb.DMatrix(train_data, units_sold),
    num_boost_round=50,
)
print("Trained model")

# Prepare the inputs outside the benchmarked function.
test_data = pd.DataFrame(
    {
        "price": [10.0, 45.0, 25.0, 15.0],
        "promo": [1.0, 0.0, 0.0, 1.0],
        "day_of_week": [5.0, 1.0, 3.0, 6.0],
        "prior_week_sales": [400.0, 80.0, 250.0, 300.0],
    }
)
con = ibis.duckdb.connect()
if PRINT_SQL:
    con.create_table("weekly_sales", obj=test_data)


def translate_to_orbital():
    orbital_pipeline = orbital.parse_xgboost_model(booster, FEATURES)
    print(orbital_pipeline)
    ibis_table = ibis.memtable(test_data).alias("weekly_sales")
    ibis_expression = orbital.translate(ibis_table, orbital_pipeline)
    return orbital_pipeline, ibis_expression


orbital_pipeline, ibis_expression = translate_to_orbital()


def main():
    if PRINT_SQL:
        sql = orbital.export_sql("weekly_sales", orbital_pipeline, dialect="duckdb")
        print("\nGenerated Query for DuckDB:")
        print(sql)
        print("\nPrediction with SQL")
        print(con.raw_sql(sql).fetchall())

    print("\nPrediction with Ibis")
    ibis_predictions = con.execute(ibis_expression)["variable"].to_numpy()
    print(ibis_predictions)

    if PREDICT_WITH_LIBRARY:
        print("\nPrediction with XGBoost")
        xgboost_predictions = booster.predict(xgb.DMatrix(test_data))
        print(xgboost_predictions)

        if ASSERT:
            assert np.allclose(ibis_predictions, xgboost_predictions, rtol=1e-4), (
                "Ibis and XGBoost predictions do not match"
            )
            print("\nIbis and XGBoost predictions match.")


if __name__ == "__main__":
    main()
