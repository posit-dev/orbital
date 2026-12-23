"""XGBoost models translate to SQL that predicts like XGBoost does.

The native interface only needs xgboost, the scikit-learn interface
and pipelines need scikit-learn too, as XGBoost estimators do.
"""

import builtins
import sys

import numpy as np
import pandas as pd
import pytest

import orbital
from orbital import types
from orbital_testing_helpers import execute_sql

FEATURES = {name: types.DoubleColumnType() for name in ("a", "b", "c", "d")}


@pytest.fixture
def xgb():
    xgboost = pytest.importorskip("xgboost")
    # The test data is tiny, so XGBoost's default of one thread per core is pure overhead.
    with xgboost.config_context(nthread=1):
        yield xgboost


@pytest.fixture
def xgb_estimators(xgb):
    """XGBoost estimators only work when scikit-learn is installed."""
    pytest.importorskip("sklearn")
    return xgb


def block_xgboost(monkeypatch, error):
    """Make importing xgboost raise ``error`` and force the lazy xgboost imports to re-run."""
    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "xgboost":
            raise error
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    monkeypatch.delitem(sys.modules, "xgboost", raising=False)
    monkeypatch.delitem(sys.modules, "orbital._xgboost", raising=False)
    monkeypatch.delattr(orbital, "_xgboost", raising=False)


def make_data(n_rows=300, n_classes=None):
    """Features with NULLs, and a target made of positive numbers or class labels."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n_rows, len(FEATURES))), columns=list(FEATURES))
    score = X["a"] + 0.5 * X["b"] ** 2 - X["c"] + rng.normal(scale=0.3, size=n_rows)
    X = X.mask(rng.random(X.shape) < 0.1)
    if n_classes is None:
        return X, 1 / (1 + np.exp(-score.to_numpy()))
    # Unbalanced classes (90/10, 80/15/5) keep XGBoost's base score away from its balanced 0.5 / zero.
    return X, np.digitize(
        score, np.quantile(score, {2: [0.9], 3: [0.8, 0.95]}[n_classes])
    )


def run_sql(parsed, data, db_connection):
    conn, dialect = db_connection
    sql = orbital.export_sql("data", parsed, dialect=dialect)
    return execute_sql(sql, conn, dialect, data)


def assert_classification(results, labels, probabilities):
    np.testing.assert_array_equal(results["output_label"].to_numpy(), labels)
    for index in range(probabilities.shape[1]):
        np.testing.assert_allclose(
            results[f"output_probability.{index}"].to_numpy(),
            probabilities[:, index],
            rtol=1e-4,
            atol=1e-5,
        )


def assert_regression(results, expected):
    np.testing.assert_allclose(
        results["variable"].to_numpy(), expected, rtol=1e-4, atol=1e-5
    )


class TestBooster:
    @pytest.mark.parametrize(
        "params",
        [
            {"objective": "reg:squarederror", "tree_method": "exact"},
            {"objective": "reg:absoluteerror"},
            {"objective": "reg:quantileerror", "quantile_alpha": 0.7},
            {"objective": "reg:logistic"},
            {"objective": "count:poisson"},
            {"objective": "reg:gamma"},
            {"objective": "reg:tweedie"},
            {"objective": "reg:squarederror", "booster": "dart", "rate_drop": 0.3},
        ],
        ids=lambda params: params.get("booster", params["objective"]),
    )
    def test_regression(self, xgb, db_connection, params):
        X, y = make_data()
        booster = xgb.train(
            {"max_depth": 3, **params}, xgb.DMatrix(X, y), num_boost_round=20
        )

        parsed = orbital.parse_xgboost_model(booster, FEATURES)

        results = run_sql(parsed, X, db_connection)
        assert_regression(results, booster.predict(xgb.DMatrix(X)))

    @pytest.mark.parametrize(
        "objective,n_classes",
        [("binary:logistic", 2), ("multi:softprob", 3), ("multi:softmax", 3)],
    )
    def test_classification(self, xgb, db_connection, objective, n_classes):
        X, y = make_data(n_classes=n_classes)
        params = {"max_depth": 3, "objective": objective}
        if n_classes > 2:
            params["num_class"] = n_classes
        booster = xgb.train(params, xgb.DMatrix(X, y), num_boost_round=20)

        parsed = orbital.parse_xgboost_model(booster, FEATURES)

        results = run_sql(parsed, X, db_connection)
        predicted = booster.predict(xgb.DMatrix(X))
        if objective == "multi:softmax":
            # Booster.predict returns labels, not probabilities.
            np.testing.assert_array_equal(results["output_label"], predicted)
            return
        if n_classes == 2:
            probabilities = np.column_stack([1 - predicted, predicted])
            labels = predicted > 0.5
        else:
            probabilities = predicted
            labels = predicted.argmax(axis=1)
        assert_classification(results, labels, probabilities)

    def test_real_columns(self, xgb, db_connection):
        X, y = make_data()
        X = X.astype(np.float32)
        booster = xgb.train({"max_depth": 4}, xgb.DMatrix(X, y), num_boost_round=30)

        parsed = orbital.parse_xgboost_model(
            booster, dict.fromkeys(X, types.FloatColumnType())
        )

        results = run_sql(parsed, X, db_connection)
        assert_regression(results, booster.predict(xgb.DMatrix(X)))

    def test_without_feature_names(self, xgb, db_connection):
        X, y = make_data()
        booster = xgb.train({"max_depth": 3}, xgb.DMatrix(X.to_numpy(), y), 10)

        parsed = orbital.parse_xgboost_model(
            booster, {"x": types.DoubleColumnType(), **{c: FEATURES[c] for c in "bcd"}}
        )

        results = run_sql(parsed, X.rename(columns={"a": "x"}), db_connection)
        assert_regression(results, booster.predict(xgb.DMatrix(X.to_numpy())))

    def test_early_stopping_uses_all_trees(self, xgb, db_connection):
        """A booster predicts with every tree, so does the SQL."""
        X, y = make_data()
        train = xgb.DMatrix(X[:200], y[:200])
        booster = xgb.train(
            {"max_depth": 6, "eta": 0.5},
            train,
            num_boost_round=100,
            evals=[(xgb.DMatrix(X[200:], y[200:]), "validation")],
            early_stopping_rounds=3,
            verbose_eval=False,
        )
        assert booster.best_iteration + 1 < booster.num_boosted_rounds()

        parsed = orbital.parse_xgboost_model(booster, FEATURES)

        results = run_sql(parsed, X, db_connection)
        assert_regression(results, booster.predict(xgb.DMatrix(X)))

    def test_passthrough_columns_are_not_model_inputs(self, xgb, db_connection):
        X, y = make_data()
        booster = xgb.train({"max_depth": 3}, xgb.DMatrix(X, y), num_boost_round=10)
        X["id"] = np.arange(len(X))

        parsed = orbital.parse_xgboost_model(
            booster, {**FEATURES, "id": types.Int64ColumnType(passthrough=True)}
        )

        results = run_sql(parsed, X, db_connection)
        assert_regression(results, booster.predict(xgb.DMatrix(X[list(FEATURES)])))


class TestEstimators:
    @pytest.mark.parametrize(
        "make_model",
        [
            lambda xgb: xgb.XGBRegressor(n_estimators=20, max_depth=3),
            lambda xgb: xgb.XGBRFRegressor(n_estimators=10, max_depth=3),
            lambda xgb: xgb.XGBRegressor(
                n_estimators=20, max_depth=3, objective="count:poisson"
            ),
            lambda xgb: xgb.XGBRegressor(
                n_estimators=20, max_depth=3, booster="dart", rate_drop=0.3
            ),
        ],
        ids=["regressor", "random-forest", "poisson", "dart"],
    )
    def test_regression(self, xgb_estimators, db_connection, make_model):
        X, y = make_data()
        model = make_model(xgb_estimators).fit(X, y)

        parsed = orbital.parse_xgboost_model(model, FEATURES)

        results = run_sql(parsed, X, db_connection)
        assert_regression(results, model.predict(X))

    def test_fitted_on_numpy(self, xgb_estimators, db_connection):
        X, y = make_data()
        model = xgb_estimators.XGBRegressor(n_estimators=20, max_depth=3)
        model.fit(X.to_numpy(), y)

        parsed = orbital.parse_xgboost_model(model, FEATURES)

        results = run_sql(parsed, X, db_connection)
        assert_regression(results, model.predict(X.to_numpy()))

    @pytest.mark.parametrize(
        "make_model,n_classes",
        [
            (lambda xgb: xgb.XGBClassifier(n_estimators=20, max_depth=3), 2),
            (lambda xgb: xgb.XGBClassifier(n_estimators=20, max_depth=3), 3),
            (
                lambda xgb: xgb.XGBClassifier(
                    n_estimators=20, max_depth=3, objective="multi:softmax"
                ),
                3,
            ),
            (lambda xgb: xgb.XGBRFClassifier(n_estimators=10, max_depth=3), 3),
        ],
        ids=["binary", "multiclass", "softmax", "random-forest"],
    )
    def test_classification(self, xgb_estimators, db_connection, make_model, n_classes):
        X, y = make_data(n_classes=n_classes)
        model = make_model(xgb_estimators).fit(X, y)

        parsed = orbital.parse_xgboost_model(model, FEATURES)

        results = run_sql(parsed, X, db_connection)
        assert_classification(results, model.predict(X), model.predict_proba(X))

    def test_early_stopping_uses_trees_up_to_best_iteration(
        self, xgb_estimators, db_connection
    ):
        """Three classes build three trees per round, and each class starts from its own score."""
        X, y = make_data(n_classes=3)
        model = xgb_estimators.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.5,
            early_stopping_rounds=3,
        ).fit(X[:200], y[:200], eval_set=[(X[200:], y[200:])], verbose=False)
        assert model.best_iteration + 1 < model.n_estimators

        parsed = orbital.parse_xgboost_model(model, FEATURES)

        results = run_sql(parsed, X, db_connection)
        assert_classification(results, model.predict(X), model.predict_proba(X))

    def test_reloaded_model(self, xgb_estimators, db_connection, tmp_path):
        """A model trained natively and reloaded into an estimator keeps its predictions."""
        X, y = make_data()
        booster = xgb_estimators.train(
            {"max_depth": 3}, xgb_estimators.DMatrix(X, y), num_boost_round=10
        )
        booster.save_model(tmp_path / "model.json")
        model = xgb_estimators.XGBRegressor()
        model.load_model(tmp_path / "model.json")

        parsed = orbital.parse_xgboost_model(model, FEATURES)

        results = run_sql(parsed, X, db_connection)
        assert_regression(results, model.predict(X))


@pytest.mark.usefixtures("xgb_estimators")
class TestPipeline:
    @pytest.mark.parametrize("wrapping", ["bare", "model_only", "scaled"])
    @pytest.mark.parametrize(
        "make_model,n_classes",
        [
            (lambda xgb: xgb.XGBRegressor(n_estimators=20, max_depth=3), None),
            (
                lambda xgb: xgb.XGBRegressor(
                    n_estimators=20, max_depth=3, objective="reg:tweedie"
                ),
                None,
            ),
            (lambda xgb: xgb.XGBClassifier(n_estimators=20, max_depth=3), 2),
            (lambda xgb: xgb.XGBClassifier(n_estimators=20, max_depth=3), 3),
        ],
        ids=["regressor", "tweedie", "binary", "multiclass"],
    )
    def test_matches_xgboost(self, xgb, db_connection, make_model, n_classes, wrapping):
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        X, y = make_data(n_classes=n_classes)
        steps = [("model", make_model(xgb))]
        if wrapping == "scaled":
            steps.insert(0, ("scaler", StandardScaler()))
        pipeline = (steps[0][1] if wrapping == "bare" else Pipeline(steps)).fit(X, y)

        parsed = orbital.parse_pipeline(pipeline, FEATURES)

        results = run_sql(parsed, X, db_connection)
        if n_classes is None:
            assert_regression(results, pipeline.predict(X))
        else:
            assert_classification(
                results, pipeline.predict(X), pipeline.predict_proba(X)
            )

    def test_real_columns_without_preprocessing(self, xgb, db_connection):
        from sklearn.pipeline import Pipeline

        X, y = make_data()
        X = X.astype(np.float32)
        pipeline = Pipeline([("model", xgb.XGBRegressor(n_estimators=20))]).fit(X, y)

        parsed = orbital.parse_pipeline(
            pipeline, dict.fromkeys(FEATURES, types.FloatColumnType())
        )

        results = run_sql(parsed, X, db_connection)
        assert_regression(results, pipeline.predict(X))

    @pytest.mark.parametrize("sparse_encoder", [False, True])
    def test_dense_one_hot_encoding(self, xgb, db_connection, sparse_encoder):
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder

        X, y = make_data()
        X["kind"] = np.where(X["a"].fillna(0) > 0, "up", "down")
        pipeline = Pipeline(
            [
                (
                    "prepare",
                    ColumnTransformer(
                        [
                            (
                                "kind",
                                OneHotEncoder(sparse_output=sparse_encoder),
                                ["kind"],
                            )
                        ],
                        remainder="passthrough",
                        sparse_threshold=0,
                    ),
                ),
                ("model", xgb.XGBRegressor(n_estimators=10, max_depth=3)),
            ]
        ).fit(X, y)

        parsed = orbital.parse_pipeline(
            pipeline, {**FEATURES, "kind": types.StringColumnType()}
        )

        results = run_sql(parsed, X, db_connection)
        assert_regression(results, pipeline.predict(X))

    @pytest.mark.parametrize(
        "nesting", ["encoder", "top_level", "pipeline", "feature_union"]
    )
    def test_sparse_preprocessing_is_rejected(self, xgb, nesting):
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import FeatureUnion, Pipeline
        from sklearn.preprocessing import OneHotEncoder

        X, y = make_data()
        X["kind"] = (X["a"].fillna(0) * 3).round().astype(str)
        prepare = ColumnTransformer([("kind", OneHotEncoder(), ["kind"])])
        if nesting == "encoder":
            prepare = OneHotEncoder()
        elif nesting == "pipeline":
            prepare = Pipeline([("inner", prepare)])
        elif nesting == "feature_union":
            prepare = FeatureUnion([("inner", prepare)])
        pipeline = Pipeline(
            [("prepare", prepare), ("model", xgb.XGBRegressor(n_estimators=3))]
        ).fit(X[["kind"]], y)

        with pytest.raises(NotImplementedError, match="sparse_threshold=0"):
            orbital.parse_pipeline(pipeline, {"kind": types.StringColumnType()})

    @pytest.mark.parametrize("nesting", ["pipeline", "meta_estimator"])
    def test_nested_models_are_rejected(self, xgb, nesting):
        from sklearn.ensemble import VotingRegressor
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        X, y = make_data()
        model = xgb.XGBRegressor(n_estimators=3)
        if nesting == "pipeline":
            model = Pipeline([("model", model)])
        else:
            model = VotingRegressor([("xgb", model)])
        pipeline = Pipeline([("scaler", StandardScaler()), ("model", model)])
        pipeline.fit(X, y)

        with pytest.raises(NotImplementedError, match="last step"):
            orbital.parse_pipeline(pipeline, FEATURES)

    @pytest.mark.parametrize(
        "column_type",
        [types.FloatColumnType(), types.Int64ColumnType()],
        ids=["real", "int64"],
    )
    def test_numeric_columns_after_preprocessing_must_be_double(self, xgb, column_type):
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        X, y = make_data()
        pipeline = make_pipeline(StandardScaler(), xgb.XGBRegressor(n_estimators=3))
        pipeline.fit(X, y)

        with pytest.raises(ValueError, match="DoubleColumnType"):
            orbital.parse_pipeline(pipeline, dict.fromkeys(FEATURES, column_type))

    @pytest.mark.parametrize("dtype,divisor", [(np.int64, 1), (np.float32, 7)])
    def test_integer_and_real_data_declared_double_after_preprocessing(
        self, xgb, db_connection, dtype, divisor
    ):
        """Values sit exactly on the splits, so they must be scaled as float64.

        predict() scales float32 data in float32, so it is compared on float64.
        """
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        rng = np.random.default_rng(0)
        X = pd.DataFrame(
            rng.integers(0, 1000, size=(2000, len(FEATURES))) / divisor,
            columns=list(FEATURES),
        ).astype(dtype)
        y = np.sin(X["a"] / 37.0) + X["b"] / 500
        pipeline = make_pipeline(
            StandardScaler(), xgb.XGBRegressor(n_estimators=50, max_depth=6)
        ).fit(X, y)

        parsed = orbital.parse_pipeline(pipeline, FEATURES)

        results = run_sql(parsed, X, db_connection)
        assert_regression(results, pipeline.predict(X.astype(np.float64)))

    def test_features_must_be_the_trained_columns(self, xgb):
        from sklearn.pipeline import Pipeline

        X, y = make_data()
        pipeline = Pipeline([("model", xgb.XGBRegressor(n_estimators=3))]).fit(X, y)

        with pytest.raises(ValueError, match="same order"):
            orbital.parse_pipeline(pipeline, dict(reversed(FEATURES.items())))

    def test_scikit_learn_estimators_still_parse(self, xgb, db_connection):
        from sklearn.linear_model import LinearRegression

        X, y = make_data()
        X = X.fillna(0)
        model = LinearRegression().fit(X, y)

        results = run_sql(orbital.parse_pipeline(model, FEATURES), X, db_connection)

        assert_regression(results, model.predict(X))

    def test_pipelines_without_xgboost_do_not_import_it(self, monkeypatch):
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import Pipeline

        X, y = make_data()
        pipeline = Pipeline([("model", LinearRegression())]).fit(X.fillna(0), y)
        block_xgboost(monkeypatch, ImportError("must not be imported"))

        orbital.parse_pipeline(pipeline, FEATURES)


class TestUnsupportedModels:
    @pytest.mark.parametrize(
        "train,message",
        [
            (
                lambda xgb, X, y: xgb.train(
                    {"booster": "gblinear"}, xgb.DMatrix(X, y), num_boost_round=3
                ),
                "gblinear",
            ),
            (
                lambda xgb, X, y: xgb.train(
                    {"objective": "survival:cox"}, xgb.DMatrix(X, y), num_boost_round=3
                ),
                "survival:cox",
            ),
            (
                lambda xgb, X, y: xgb.train(
                    {"objective": "binary:logitraw"},
                    xgb.DMatrix(X, (y > 0.5).astype(int)),
                    num_boost_round=3,
                ),
                "binary:logitraw",
            ),
            (
                lambda xgb, X, y: xgb.train(
                    {"objective": "reg:squarederror"},
                    xgb.DMatrix(X, np.column_stack([y, y])),
                    num_boost_round=3,
                ),
                "multiple targets",
            ),
            (
                lambda xgb, X, y: xgb.train(
                    {
                        "objective": "multi:softprob",
                        "num_class": 3,
                        "tree_method": "hist",
                        "multi_strategy": "multi_output_tree",
                    },
                    xgb.DMatrix(X, np.digitize(y, [0.3, 0.6])),
                    num_boost_round=3,
                ),
                "multi_output_tree",
            ),
            (
                lambda xgb, X, y: xgb.train(
                    {},
                    xgb.DMatrix(
                        X.assign(a=np.where(X["a"] > 0, "p", "n")).astype(
                            {"a": "category"}
                        ),
                        y,
                        enable_categorical=True,
                    ),
                    num_boost_round=3,
                ),
                "Categorical",
            ),
        ],
        ids=[
            "gblinear",
            "survival",
            "logitraw",
            "multi-output",
            "multi-output-tree",
            "categorical",
        ],
    )
    def test_booster(self, xgb, train, message):
        X, y = make_data()
        booster = train(xgb, X, y)

        with pytest.raises(NotImplementedError, match=message):
            orbital.parse_xgboost_model(booster, FEATURES)

    @pytest.mark.parametrize(
        "train,message",
        [
            (
                lambda xgb, X, y: xgb.XGBRegressor(n_estimators=3, missing=-999).fit(
                    X, y
                ),
                "missing=-999",
            ),
            (
                lambda xgb, X, y: xgb.XGBRegressor(
                    n_estimators=3, objective="reg:pseudohubererror"
                ).fit(X, y),
                "reg:pseudohubererror",
            ),
            (
                lambda xgb, X, y: xgb.XGBRanker(n_estimators=3).fit(
                    X, np.round(y * 3), qid=np.zeros(len(X), dtype=int)
                ),
                "XGBRanker",
            ),
            (
                lambda xgb, X, y: xgb.XGBRegressor(
                    n_estimators=50,
                    booster="gblinear",
                    early_stopping_rounds=2,
                    eval_metric="rmse",
                ).fit(X[:200], y[:200], eval_set=[(X[200:], y[200:])], verbose=False),
                "gblinear",
            ),
        ],
        ids=["missing", "objective", "ranker", "gblinear-early-stopping"],
    )
    @pytest.mark.parametrize("in_pipeline", [False, True])
    def test_estimator(self, xgb_estimators, train, message, in_pipeline):
        from sklearn.pipeline import Pipeline

        X, y = make_data()
        model = train(xgb_estimators, X, y)

        with pytest.raises(NotImplementedError, match=message):
            if in_pipeline:
                orbital.parse_pipeline(Pipeline([("model", model)]), FEATURES)
            else:
                orbital.parse_xgboost_model(model, FEATURES)

    def test_not_an_xgboost_model(self, xgb):
        with pytest.raises(NotImplementedError, match="str is not supported"):
            orbital.parse_xgboost_model("model", FEATURES)


class TestFeatures:
    @pytest.mark.parametrize(
        "features,message",
        [
            (dict(reversed(FEATURES.items())), "same order"),
            ({**FEATURES, "e": FEATURES["a"]}, "5 were provided"),
            ({"a": FEATURES["a"]}, "1 were provided"),
            ({**FEATURES, "b": types.Int64ColumnType()}, "same type"),
        ],
        ids=["order", "more", "fewer", "mixed-types"],
    )
    def test_must_be_the_trained_columns(self, xgb, features, message):
        X, y = make_data()
        booster = xgb.train({}, xgb.DMatrix(X, y), num_boost_round=3)

        with pytest.raises(ValueError, match=message):
            orbital.parse_xgboost_model(booster, features)

    def test_dots_in_trained_names_are_underscores(self, xgb, db_connection):
        X, y = make_data()
        booster = xgb.train(
            {"max_depth": 3},
            xgb.DMatrix(X.rename(columns={"a": "a.1"}), y),
            num_boost_round=5,
        )
        X = X.rename(columns={"a": "a_1"})

        parsed = orbital.parse_xgboost_model(
            booster,
            {"a_1": types.DoubleColumnType(), **{c: FEATURES[c] for c in "bcd"}},
        )

        results = run_sql(parsed, X, db_connection)
        expected = booster.predict(xgb.DMatrix(X.rename(columns={"a_1": "a.1"})))
        assert_regression(results, expected)


class TestParseXgboostModelImport:
    def test_without_xgboost(self, monkeypatch):
        """A clear error suggests the xgboost extra when xgboost is missing."""
        block_xgboost(
            monkeypatch,
            ModuleNotFoundError("No module named 'xgboost'", name="xgboost"),
        )
        with pytest.raises(ImportError, match=r"orbital\[xgboost\]"):
            orbital.parse_xgboost_model(object(), FEATURES)

    def test_with_broken_xgboost(self, monkeypatch):
        """An installed but failing xgboost surfaces its own error, not the install hint."""
        error = ModuleNotFoundError("No module named 'scipy'", name="scipy")
        block_xgboost(monkeypatch, error)
        with pytest.raises(ModuleNotFoundError) as exc:
            orbital.parse_xgboost_model(object(), FEATURES)
        assert exc.value is error
