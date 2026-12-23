# orbital

Convert SKLearn pipelines, PyTorch neural networks and XGBoost tree models
into SQL queries for execution in a database without the need for a Python environment.

See `examples` directory for [example pipelines](https://github.com/posit-dev/orbital/tree/main/examples) and [Documentation](https://posit-dev.github.io/orbital/)

**Warning**:

    This is a work in progress.
    You might encounter bugs or missing features.

**Note**:

    Not all transformations and models can be represented as SQL queries,
    so orbital might not be able to implement the specific pipeline you are using.

## Getting Started

Install orbital:

```bash
$ pip install orbital[sklearn]
```

A bare `pip install orbital` ships only the shared core; the `[sklearn]`,
`[pytorch]` and `[xgboost]` extras add support for the respective framework.

Prepare some data:

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

COLUMNS = ["sepal.length", "sepal.width", "petal.length", "petal.width"]

iris = load_iris(as_frame=True)
iris_x = iris.data.set_axis(COLUMNS, axis=1)

# SQL and orbital don't like dots in column names, replace them with underscores
iris_x.columns = COLUMNS = [cname.replace(".", "_") for cname in COLUMNS]

X_train, X_test, y_train, y_test = train_test_split(
    iris_x, iris.target, test_size=0.2, random_state=42
)
```

Define a Scikit-Learn pipeline and train it:

```python
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pipeline = Pipeline(
    [
        (
            "preprocess",
            ColumnTransformer(
                [("scaler", StandardScaler(with_std=False), COLUMNS)],
                remainder="passthrough",
            ),
        ),
        ("linear_regression", LinearRegression()),
    ]
)
pipeline.fit(X_train, y_train)
```

Convert the pipeline to orbital:

```python
import orbital
import orbital.types

orbital_pipeline = orbital.parse_pipeline(
    pipeline,
    features={
        "sepal_length": orbital.types.DoubleColumnType(),
        "sepal_width": orbital.types.DoubleColumnType(),
        "petal_length": orbital.types.DoubleColumnType(),
        "petal_width": orbital.types.DoubleColumnType(),
    },
)
```

You can print the pipeline to see the result:

```python
>>> print(orbital_pipeline)

ParsedPipeline(
    features={
        sepal_length: DoubleColumnType()
        sepal_width: DoubleColumnType()
        petal_length: DoubleColumnType()
        petal_width: DoubleColumnType()
    },
    steps=[
        merged_columns=Concat(
            inputs: sepal_length, sepal_width, petal_length, petal_width,
            attributes: 
             axis=1
        )
        variable1=Sub(
            inputs: merged_columns, Su_Subcst=[5.809166666666666, 3.0616666666666665, 3.7266666666666666, 1.18333333...,
            attributes: 
        )
        multiplied=MatMul(
            inputs: variable1, coef=[-0.11633479416518255, -0.05977785171980231, 0.25491374699772246, 0.5475959...,
            attributes: 
        )
        resh=Add(
            inputs: multiplied, intercept=[0.9916666666666668],
            attributes: 
        )
        variable=Reshape(
            inputs: resh, shape_tensor=[-1, 1],
            attributes: 
        )
    ],
)
```

Now we can generate the SQL from the pipeline:

```python
sql = orbital.export_sql("DATA_TABLE", orbital_pipeline, dialect="duckdb")
```

And check the resulting query:

```python
>>> print(sql)

SELECT ("t0"."sepal_length" - 5.809166666666666) * -0.11633479416518255 + 0.9916666666666668 +  
       ("t0"."sepal_width" - 3.0616666666666665) * -0.05977785171980231 + 
       ("t0"."petal_length" - 3.7266666666666666) * 0.25491374699772246 + 
       ("t0"."petal_width" - 1.1833333333333333) * 0.5475959809777828 
AS "variable" FROM "DATA_TABLE" AS "t0"
```

Once the SQL is generate, you can use it to run the pipeline on a
database. From here on the SQL can be exported and reused in other
places:

```python
>>> print("\nPrediction with SQL")
>>> duckdb.register("DATA_TABLE", X_test)
>>> print(duckdb.sql(sql).df()["variable"][:5].to_numpy())

Prediction with SQL
[ 1.23071715 -0.04010441  2.21970287  1.34966889  1.28429336]
```

We can verify that the prediction matches the one done by Scikit-Learn
by running the scikitlearn pipeline on the same set of data:

```python
>>> print("\nPrediction with SciKit-Learn")
>>> print(pipeline.predict(X_test)[:5])

Prediction with SciKit-Learn
[ 1.23071715 -0.04010441  2.21970287  1.34966889  1.28429336 ]
```

## PyTorch Neural Networks

Neural networks trained with PyTorch can be converted the same way, with
`orbital.parse_pytorch_model`:

```bash
$ pip install orbital[pytorch]
```

```python
import torch
import orbital
import orbital.types

FEATURES = {
    "amount": orbital.types.DoubleColumnType(),
    "hour": orbital.types.DoubleColumnType(),
}

# Train a tiny fraud-detection network: 2 inputs -> 8 hidden (ReLU) -> 1 sigmoid output
X_train = torch.rand(500, 2) * torch.tensor([500.0, 24.0])
y_train = (X_train[:, 0] > 250).float().unsqueeze(1)

model = torch.nn.Sequential(
    torch.nn.Linear(len(FEATURES), 8),
    torch.nn.ReLU(),
    torch.nn.Linear(8, 1),
    torch.nn.Sigmoid(),
)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(200):
    optimizer.zero_grad()
    loss = torch.nn.functional.binary_cross_entropy(model(X_train), y_train)
    loss.backward()
    optimizer.step()
```

Convert it to orbital and generate the SQL:

```python
orbital_pipeline = orbital.parse_pytorch_model(model, FEATURES)
sql = orbital.export_sql("transactions", orbital_pipeline, dialect="duckdb")
```

Run the SQL in DuckDB:

```python
import duckdb
import pandas as pd

test_data = pd.DataFrame({"amount": [50.0, 500.0], "hour": [1.0, 20.0]})
duckdb.register("transactions", test_data)
print(duckdb.sql(sql).df())
```

See [`examples/pytorch_fraud_detector.py`](https://github.com/posit-dev/orbital/blob/main/examples/pytorch_fraud_detector.py)
for the full runnable version, with realistic synthetic data and a check
against PyTorch's own predictions.

## XGBoost Tree Models

XGBoost models are converted with `orbital.parse_xgboost_model`, from a
model trained with `xgboost.train` or with the scikit-learn style estimators
(`XGBRegressor`, `XGBClassifier`, `XGBRFRegressor`, `XGBRFClassifier`):

```bash
$ pip install orbital[xgboost]
```

```python
import numpy as np
import pandas as pd
import xgboost as xgb
import orbital
import orbital.types

FEATURES = {
    "price": orbital.types.DoubleColumnType(),
    "promo": orbital.types.DoubleColumnType(),
}

# Train a tiny demand model: units sold depend on the price and on promotions
rng = np.random.default_rng(0)
X_train = pd.DataFrame(
    {"price": rng.uniform(5, 50, 500), "promo": rng.binomial(1, 0.3, 500).astype(float)}
)
y_train = 100 - 1.5 * X_train["price"] + 30 * X_train["promo"] + rng.normal(0, 5, 500)

booster = xgb.train({"max_depth": 3}, xgb.DMatrix(X_train, y_train), num_boost_round=50)
```

Convert it to orbital and generate the SQL:

```python
orbital_pipeline = orbital.parse_xgboost_model(booster, FEATURES)
sql = orbital.export_sql("weekly_sales", orbital_pipeline, dialect="duckdb")
```

Run the SQL in DuckDB:

```python
import duckdb

test_data = pd.DataFrame({"price": [10.0, 45.0], "promo": [1.0, 0.0]})
duckdb.register("weekly_sales", test_data)
print(duckdb.sql(sql).df())
```

The native interface only needs `xgboost`, scikit-learn is not required.
The scikit-learn style estimators can be passed to
`orbital.parse_xgboost_model` too, or be the last step of a scikit-learn
pipeline given to `orbital.parse_pipeline` (this needs
`pip install orbital[sklearn,xgboost]`).

Only tree boosters (`gbtree` and `dart`) with numeric features and a single
output are supported, for regression, binary classification and multiclass
classification. Any other model is rejected with an error that names what is
not supported. Only SQL `NULL` is a missing value: `NaN` stored in a float
column is not handled, so replace it with `NULL`. See
[Learn More](https://posit-dev.github.io/orbital/learnmore/#xgboost-models) for the details.

See [`examples/xgboost_demand_regressor.py`](https://github.com/posit-dev/orbital/blob/main/examples/xgboost_demand_regressor.py)
for the native interface and [`examples/pipeline_xgboost_classifier.py`](https://github.com/posit-dev/orbital/blob/main/examples/pipeline_xgboost_classifier.py)
for a scikit-learn pipeline, both with a check against XGBoost's own predictions.

## Supported Models

orbital currently supports the following models:

-   Linear Regression
-   Logistic Regression
-   Lasso Regression
-   Elastic Net
-   Decision Tree Regressor
-   Decision Tree Classifier
-   Random Forest Classifier
-   Gradient Boosting Regressor
-   Gradient Boosting Classifier
-   Multi-Layer Perceptron (scikit-learn `MLPClassifier`/`MLPRegressor`)
-   Neural Networks (PyTorch, feed-forward architectures)
-   XGBoost tree models (`xgboost.Booster`, `XGBRegressor`, `XGBClassifier`,
    `XGBRFRegressor`, `XGBRFClassifier`)

Neural network support, for both frameworks, is limited to feed-forward
architectures: convolutional, recurrent, attention, and embedding layers
are not supported.

# Contributing

Before contributing make sure you read ``.github/copilot-instructions.md``,
those are guidelines that are meaningful both to human developers and
agents working on the codebase.

## Testing

Setup testing environment:

```bash
$ uv sync --no-dev --extra test --extra sklearn --extra pytorch --extra xgboost
```

Run Tests:

```bash
$ uv run --no-sync pytest -v
```

Try Examples:

```bash
$ uv run examples/pipeline_lineareg.py
```

## Development

Setup a development environment:

```bash
$ uv sync
```
