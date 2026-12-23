import operator

import duckdb
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    ExtraTreeClassifier,
    ExtraTreeRegressor,
)

import orbital
from orbital import types
from orbital.translation.steps.trees.tree import float32_split_threshold
from orbital_testing_helpers import execute_sql, tree_columns

BINARY_FRACTIONS = [0.9, 0.1]
THREE_CLASS_FRACTIONS = [0.8, 0.15, 0.05]

UNBALANCED_CLASSIFIERS = {
    "decision_tree": lambda: DecisionTreeClassifier(max_depth=3, random_state=0),
    "extra_tree": lambda: ExtraTreeClassifier(max_depth=3, random_state=0),
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=5, max_depth=3, random_state=0
    ),
    "extra_trees": lambda: ExtraTreesClassifier(
        n_estimators=5, max_depth=3, random_state=0
    ),
    "gradient_boosting": lambda: GradientBoostingClassifier(
        n_estimators=5, max_depth=2, random_state=0
    ),
    "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(
        max_iter=5, max_depth=2, random_state=0
    ),
}

UNBALANCED_CLASSIFIER_CASES = [
    pytest.param(make_model, fractions, id=f"{name}-{len(fractions)}_classes")
    for name, make_model in UNBALANCED_CLASSIFIERS.items()
    for fractions in (BINARY_FRACTIONS, THREE_CLASS_FRACTIONS)
] + [
    pytest.param(
        lambda: GradientBoostingClassifier(
            n_estimators=5, max_depth=2, init="zero", random_state=0
        ),
        fractions,
        id=f"gradient_boosting_zero_init-{len(fractions)}_classes",
        marks=pytest.mark.xfail(
            len(fractions) == 3,
            raises=IndexError,
            strict=True,
            reason="The model has one base value for three classes, "
            "and the export reads one per class",
        ),
    )
    for fractions in (BINARY_FRACTIONS, THREE_CLASS_FRACTIONS)
]

UNBALANCED_REGRESSORS = [
    pytest.param(
        lambda: DecisionTreeRegressor(max_depth=3, random_state=0), id="decision_tree"
    ),
    pytest.param(
        lambda: ExtraTreeRegressor(max_depth=3, random_state=0), id="extra_tree"
    ),
    pytest.param(
        lambda: RandomForestRegressor(n_estimators=5, max_depth=3, random_state=0),
        id="random_forest",
    ),
    pytest.param(
        lambda: ExtraTreesRegressor(n_estimators=5, max_depth=3, random_state=0),
        id="extra_trees",
    ),
    pytest.param(
        lambda: GradientBoostingRegressor(n_estimators=5, max_depth=2, random_state=0),
        id="gradient_boosting",
    ),
    pytest.param(
        lambda: HistGradientBoostingRegressor(max_iter=5, max_depth=2, random_state=0),
        id="hist_gradient_boosting",
    ),
    pytest.param(
        lambda: HistGradientBoostingRegressor(
            loss="poisson", max_iter=5, max_depth=2, random_state=0
        ),
        id="hist_gradient_boosting_poisson",
        marks=pytest.mark.xfail(
            raises=AssertionError,
            strict=True,
            reason="The SQL returns the raw score, without the exponential "
            "of the poisson link",
        ),
    ),
]


# Run every tree-based test twice: once with the default single-sum tree
# layout, once with each tree materialised as its own subquery column. Both
# produce SQL that is logically equivalent, so predictions must match exactly.
@pytest.mark.parametrize("separate_trees", [False, True])
class TestTreeBasedPipelines:
    """Test suite for tree-based machine learning pipelines and their SQL exports."""

    # Decision Tree Tests
    def test_decision_tree_classifier(self, iris_data, db_connection, separate_trees):
        """Test a decision tree classifier pipeline with preprocessing."""
        df, _ = iris_data
        conn, dialect = db_connection

        # Use binary classification for simplicity
        binary_df = df[df["target"].isin([0, 1])].copy()
        binary_df = pd.concat([binary_df.iloc[:10], binary_df.iloc[-10:]])
        binary_df = binary_df.reset_index(drop=True)

        # Add StandardScaler as preprocessing step
        sklearn_pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),  # Normalize features
                ("classifier", DecisionTreeClassifier(max_depth=3, random_state=42)),
            ]
        )

        X = binary_df["petal_length"].to_frame()
        y = binary_df["target"]
        sklearn_pipeline.fit(X, y)
        sklearn_proba = sklearn_pipeline.predict_proba(X)
        sklearn_class = sklearn_pipeline.predict(X)

        features = {fname: types.FloatColumnType() for fname in ["petal_length"]}
        parsed_pipeline = orbital.parse_pipeline(sklearn_pipeline, features=features)

        sql = orbital.export_sql(
            "data", parsed_pipeline, dialect=dialect, separate_trees=separate_trees
        )
        sql_results = execute_sql(sql, conn, dialect, binary_df)

        sklearn_proba_df = pd.DataFrame(
            sklearn_proba, columns=sklearn_pipeline.classes_, index=binary_df.index
        )

        np.testing.assert_allclose(
            sql_results["output_label"].to_numpy(), sklearn_class
        )
        for class_label in sklearn_pipeline.classes_:
            np.testing.assert_allclose(
                sql_results[f"output_probability.{class_label}"].values.flatten(),
                sklearn_proba_df[class_label].values.flatten(),
            )

    def test_decision_tree_regressor(self, iris_data, db_connection, separate_trees):
        """Test a decision tree regressor pipeline with feature selection."""
        df, feature_names = iris_data
        conn, dialect = db_connection

        # Add feature selection as preprocessing step
        sklearn_pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),  # Standardize features
                ("normalizer", MinMaxScaler()),  # Then scale to
                ("regressor", DecisionTreeRegressor(max_depth=3, random_state=42)),
            ]
        )

        X = df[feature_names]
        y = df["target"]
        sklearn_pipeline.fit(X, y)
        sklearn_preds = sklearn_pipeline.predict(X)

        features = {fname: types.FloatColumnType() for fname in feature_names}
        parsed_pipeline = orbital.parse_pipeline(sklearn_pipeline, features=features)

        sql = orbital.export_sql(
            "data", parsed_pipeline, dialect=dialect, separate_trees=separate_trees
        )

        sql_results = execute_sql(sql, conn, dialect, df)
        np.testing.assert_allclose(
            sql_results.values.flatten(),
            sklearn_preds.flatten(),
            rtol=1e-4,
            atol=1e-4,
        )

    # Gradient Boosting Tests
    def test_gradient_boosting_classifier(
        self, iris_data, db_connection, separate_trees
    ):
        """Test a gradient boosting classifier with categorical preprocessing."""
        df, feature_names = iris_data
        conn, dialect = db_connection

        # Create a deterministic categorical feature based on petal_length
        # This creates predictable categories that can be debugged
        def assign_quality(length):
            if length < 3:
                return "low"
            elif length < 5:
                return "medium"
            else:
                return "high"

        df["quality"] = df["petal_length"].apply(assign_quality)

        # Use ColumnTransformer for mixed preprocessing
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), feature_names),
                ("cat", OneHotEncoder(), ["quality"]),
            ]
        )

        sklearn_pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    GradientBoostingClassifier(
                        n_estimators=10, max_depth=3, random_state=42
                    ),
                ),
            ]
        )

        # Use all classes, not just binary
        X = df[feature_names + ["quality"]]
        y = df["target"]
        sklearn_pipeline.fit(X, y)
        sklearn_class = sklearn_pipeline.predict(X)

        features = {fname: types.FloatColumnType() for fname in feature_names}
        features["quality"] = types.StringColumnType()
        parsed_pipeline = orbital.parse_pipeline(sklearn_pipeline, features=features)

        sql = orbital.export_sql(
            "data", parsed_pipeline, dialect=dialect, separate_trees=separate_trees
        )
        sql_results = execute_sql(sql, conn, dialect, df)

        np.testing.assert_allclose(
            sql_results["output_label"].to_numpy(), sklearn_class
        )

        sklearn_proba = sklearn_pipeline.predict_proba(X)
        sklearn_proba_df = pd.DataFrame(
            sklearn_proba, columns=sklearn_pipeline.classes_, index=df.index
        )
        for class_label in sklearn_pipeline.classes_:
            np.testing.assert_allclose(
                sql_results[f"output_probability.{class_label}"].to_numpy(),
                sklearn_proba_df[class_label].values.flatten(),
                rtol=1e-4,
                atol=1e-4,
            )

    def test_gradient_boosting_regressor(
        self, iris_data, db_connection, separate_trees
    ):
        """Test a gradient boosting regressor with standardization."""
        df, feature_names = iris_data
        conn, dialect = db_connection

        # Add StandardScaler as preprocessing
        sklearn_pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    GradientBoostingRegressor(
                        n_estimators=10, max_depth=3, random_state=42
                    ),
                ),
            ]
        )

        X = df[feature_names]
        y = df["target"]
        sklearn_pipeline.fit(X, y)
        sklearn_preds = sklearn_pipeline.predict(X)

        features = {fname: types.FloatColumnType() for fname in feature_names}
        parsed_pipeline = orbital.parse_pipeline(sklearn_pipeline, features=features)

        sql = orbital.export_sql(
            "data", parsed_pipeline, dialect=dialect, separate_trees=separate_trees
        )
        sql_results = execute_sql(sql, conn, dialect, df)

        np.testing.assert_allclose(
            sql_results["variable"].to_numpy(),
            sklearn_preds.flatten(),
            rtol=1e-4,
            atol=1e-4,
        )

    def test_hist_gradient_boosting_classifier_with_nulls(
        self, db_connection, separate_trees
    ):
        """NULL features follow the missing-value branch chosen by the model."""
        conn, dialect = db_connection
        X, y = load_breast_cancer(return_X_y=True, as_frame=True)
        X.columns = [f"f{i}" for i in range(X.shape[1])]
        X = X.mask(np.random.default_rng(0).random(X.shape) < 0.1)

        sklearn_pipeline = Pipeline(
            [("classifier", HistGradientBoostingClassifier(max_iter=5, max_depth=3))]
        )
        sklearn_pipeline.fit(X, y)

        features = {fname: types.DoubleColumnType() for fname in X.columns}
        parsed_pipeline = orbital.parse_pipeline(sklearn_pipeline, features=features)
        sql = orbital.export_sql(
            "data", parsed_pipeline, dialect=dialect, separate_trees=separate_trees
        )
        sql_results = execute_sql(sql, conn, dialect, X)

        np.testing.assert_array_equal(
            sql_results["output_label"].to_numpy(), sklearn_pipeline.predict(X)
        )
        sklearn_proba = sklearn_pipeline.predict_proba(X)
        for index, class_label in enumerate(sklearn_pipeline.classes_):
            np.testing.assert_allclose(
                sql_results[f"output_probability.{class_label}"].to_numpy(),
                sklearn_proba[:, index],
                rtol=1e-4,
                atol=1e-4,
            )

    def test_hist_gradient_boosting_regressor_with_nulls(
        self, diabetes_data, db_connection, separate_trees
    ):
        """NULL features follow the missing-value branch chosen by the model."""
        df, feature_names = diabetes_data
        conn, dialect = db_connection
        X = df[feature_names].mask(
            np.random.default_rng(0).random((len(df), len(feature_names))) < 0.1
        )

        sklearn_pipeline = Pipeline(
            [("regressor", HistGradientBoostingRegressor(max_iter=5, max_depth=3))]
        )
        sklearn_pipeline.fit(X, df["target"])

        features = {fname: types.DoubleColumnType() for fname in feature_names}
        parsed_pipeline = orbital.parse_pipeline(sklearn_pipeline, features=features)
        sql = orbital.export_sql(
            "data", parsed_pipeline, dialect=dialect, separate_trees=separate_trees
        )
        sql_results = execute_sql(sql, conn, dialect, X)

        np.testing.assert_allclose(
            sql_results["variable"].to_numpy(),
            sklearn_pipeline.predict(X),
            rtol=1e-4,
            atol=1e-4,
        )

    # Random Forest Tests
    def test_random_forest_classifier(self, iris_data, db_connection, separate_trees):
        """Test a random forest classifier with mixed preprocessing."""
        df, feature_names = iris_data
        conn, dialect = db_connection

        # Create a deterministic categorical feature based on sepal_width
        # This creates predictable regions that can be debugged
        def assign_region(width):
            if width < 3.0:
                return "north"
            elif width < 3.4:
                return "east"
            elif width < 3.8:
                return "south"
            else:
                return "west"

        # Apply to the full dataset (all classes)
        df["region"] = df["sepal_width"].apply(assign_region)

        # Use ColumnTransformer to handle mixed data types
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), feature_names),
                ("cat", OneHotEncoder(), ["region"]),
            ]
        )

        sklearn_pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=10, max_depth=3, random_state=42
                    ),
                ),
            ]
        )

        # Use all classes, not just binary
        X = df[feature_names + ["region"]]
        y = df["target"]
        sklearn_pipeline.fit(X, y)
        sklearn_class = sklearn_pipeline.predict(X)

        features = {fname: types.FloatColumnType() for fname in feature_names}
        features["region"] = types.StringColumnType()
        parsed_pipeline = orbital.parse_pipeline(sklearn_pipeline, features=features)

        sql = orbital.export_sql(
            "data", parsed_pipeline, dialect=dialect, separate_trees=separate_trees
        )
        sql_results = execute_sql(sql, conn, dialect, df)

        np.testing.assert_allclose(
            sql_results["output_label"].to_numpy(), sklearn_class
        )

        sklearn_proba = sklearn_pipeline.predict_proba(X)
        sklearn_proba_df = pd.DataFrame(
            sklearn_proba, columns=sklearn_pipeline.classes_, index=df.index
        )
        for class_label in sklearn_pipeline.classes_:
            np.testing.assert_allclose(
                sql_results[f"output_probability.{class_label}"].to_numpy(),
                sklearn_proba_df[class_label].values.flatten(),
                rtol=1e-3,
                atol=1e-6,
            )

    def test_binary_random_forest_classifier(
        self, iris_data, db_connection, separate_trees
    ):
        """Test a binary random forest classifier with mixed preprocessing."""
        df, feature_names = iris_data
        conn, dialect = db_connection

        # Add categorical feature for more realistic preprocessing
        binary_df = df[df["target"].isin([0, 1])].copy()
        binary_df["region"] = np.random.choice(
            ["north", "south", "east", "west"], size=binary_df.shape[0]
        )

        # Use ColumnTransformer to handle mixed data types
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), feature_names),
                ("cat", OneHotEncoder(), ["region"]),
            ]
        )

        sklearn_pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=10, max_depth=3, random_state=42
                    ),
                ),
            ]
        )

        X = binary_df[feature_names + ["region"]]
        y = binary_df["target"]
        sklearn_pipeline.fit(X, y)
        sklearn_class = sklearn_pipeline.predict(X)

        features = dict(
            {fname: types.FloatColumnType() for fname in feature_names},
            region=types.StringColumnType(),
        )
        parsed_pipeline = orbital.parse_pipeline(sklearn_pipeline, features=features)

        # Test prediction
        sql = orbital.export_sql(
            "data", parsed_pipeline, dialect=dialect, separate_trees=separate_trees
        )
        sql_results = execute_sql(sql, conn, dialect, binary_df)
        np.testing.assert_allclose(
            sql_results["output_label"].to_numpy(), sklearn_class
        )

        # Test probabilities with more tolerance for rounding differences
        sklearn_proba = sklearn_pipeline.predict_proba(X)
        sklearn_proba_df = pd.DataFrame(
            sklearn_proba, columns=sklearn_pipeline.classes_
        )
        for class_label in sklearn_pipeline.classes_:
            np.testing.assert_allclose(
                sql_results[f"output_probability.{class_label}"].to_numpy(),
                sklearn_proba_df[class_label].values.flatten(),
                rtol=0.15,  # Increased tolerance for rounding differences in probabilities
                atol=0.15,  # Increased tolerance for rounding differences in probabilities
            )

    @pytest.mark.parametrize("make_model,class_fractions", UNBALANCED_CLASSIFIER_CASES)
    def test_unbalanced_classes(
        self, db_connection, separate_trees, make_model, class_fractions
    ):
        """Skewed class frequencies shift the base values of the boosted models."""
        conn, dialect = db_connection
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd"))
        score = X["a"] - X["c"] + rng.normal(scale=0.5, size=len(X))
        y = np.digitize(score, np.quantile(score, np.cumsum(class_fractions)[:-1]))
        pipeline = Pipeline([("model", make_model())]).fit(X, y)

        parsed = orbital.parse_pipeline(
            pipeline, {name: types.DoubleColumnType() for name in X.columns}
        )
        sql = orbital.export_sql(
            "data", parsed, dialect=dialect, separate_trees=separate_trees
        )
        sql_results = execute_sql(sql, conn, dialect, X)

        np.testing.assert_array_equal(
            sql_results["output_label"].to_numpy(), pipeline.predict(X)
        )
        probabilities = pipeline.predict_proba(X)
        for index, class_label in enumerate(pipeline.classes_):
            np.testing.assert_allclose(
                sql_results[f"output_probability.{class_label}"].to_numpy(),
                probabilities[:, index],
                rtol=1e-4,
                atol=1e-5,
            )

    @pytest.mark.parametrize("make_model", UNBALANCED_REGRESSORS)
    def test_skewed_target(self, db_connection, separate_trees, make_model):
        """A long right tail moves the base value far from the typical target."""
        conn, dialect = db_connection
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd"))
        y = np.exp(X["a"] - X["c"] + rng.normal(scale=0.5, size=len(X)))
        pipeline = Pipeline([("model", make_model())]).fit(X, y)

        parsed = orbital.parse_pipeline(
            pipeline, {name: types.DoubleColumnType() for name in X.columns}
        )
        sql = orbital.export_sql(
            "data", parsed, dialect=dialect, separate_trees=separate_trees
        )
        sql_results = execute_sql(sql, conn, dialect, X)

        np.testing.assert_allclose(
            sql_results["variable"].to_numpy(),
            pipeline.predict(X),
            rtol=1e-4,
            atol=1e-5,
        )


@pytest.mark.parametrize("separate_trees", [False, True])
class TestTreePostTransformations:
    def test_gradient_boosting_binary_classification_post_transform_bug(
        self, db_connection, separate_trees
    ):
        """Test that GBM binary classification applies post-transforms correctly."""
        conn, dialect = db_connection

        # Create mock binary classification data
        X, y = make_classification(n_samples=100, n_features=20, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        sklearn_pipeline = Pipeline(
            [
                (
                    "preprocess",
                    ColumnTransformer(
                        [("scaler", StandardScaler(with_std=False), [0, 1, 2])],
                        remainder="passthrough",
                    ),
                ),
                (
                    "gbm",
                    GradientBoostingClassifier(
                        max_depth=1, n_estimators=1, random_state=42
                    ),
                ),
            ]
        )

        sklearn_pipeline.fit(X_train, y_train)
        sklearn_proba = sklearn_pipeline.predict_proba(X_train)
        sklearn_predictions = sklearn_pipeline.predict(X_train)

        n_cols = len(X_train[0])
        nm_cols = [f"var_{i}" for i in range(n_cols)]
        features = {n: types.DoubleColumnType() for n in nm_cols}

        parsed_pipeline = orbital.parse_pipeline(sklearn_pipeline, features=features)
        sql = orbital.export_sql(
            "data", parsed_pipeline, dialect=dialect, separate_trees=separate_trees
        )

        test_data = pd.DataFrame(X_train, columns=nm_cols)
        sql_results = execute_sql(sql, conn, dialect, test_data)

        # Probabilities should sum to 1
        prob_0 = sql_results["output_probability.0"].to_numpy()
        prob_1 = sql_results["output_probability.1"].to_numpy()
        prob_sums = prob_0 + prob_1
        np.testing.assert_allclose(
            prob_sums,
            1.0,
            rtol=1e-6,
            atol=1e-6,
            err_msg="Probabilities don't sum to 1.0 due to incorrect post-transform order in GBM binary classification",
        )

        # Compare individual class probabilities with sklearn
        sklearn_prob_0 = sklearn_proba[:, 0]  # Class 0 probabilities
        sklearn_prob_1 = sklearn_proba[:, 1]  # Class 1 probabilities
        np.testing.assert_allclose(
            prob_1,
            sklearn_prob_1,
            rtol=1e-4,
            atol=1e-4,
            err_msg="Class 1 probabilities don't match sklearn due to incorrect post-transform",
        )
        np.testing.assert_allclose(
            prob_0,
            sklearn_prob_0,
            rtol=1e-4,
            atol=1e-4,
            err_msg="Class 0 probabilities don't match sklearn due to incorrect post-transform order",
        )

        # Predictions should match sklearn
        sql_predictions = sql_results["output_label"].to_numpy()
        np.testing.assert_array_equal(
            sql_predictions,
            sklearn_predictions,
            err_msg="Predictions don't match sklearn due to incorrect probability calculations",
        )

    def test_random_forest_binary_classification_post_transform_check(
        self, db_connection, separate_trees
    ):
        """Test RandomForest binary classification works correctly because it uses post_transform="NONE"."""
        conn, dialect = db_connection

        # Create mock binary classification data
        X, y = make_classification(n_samples=100, n_features=20, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        sklearn_pipeline = Pipeline(
            [
                (
                    "preprocess",
                    ColumnTransformer(
                        [("scaler", StandardScaler(with_std=False), [0, 1, 2])],
                        remainder="passthrough",
                    ),
                ),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=10, max_depth=3, random_state=42
                    ),
                ),
            ]
        )

        sklearn_pipeline.fit(X_train, y_train)
        sklearn_proba = sklearn_pipeline.predict_proba(X_train)
        sklearn_predictions = sklearn_pipeline.predict(X_train)

        n_cols = len(X_train[0])
        nm_cols = [f"var_{i}" for i in range(n_cols)]
        features = {n: types.DoubleColumnType() for n in nm_cols}

        parsed_pipeline = orbital.parse_pipeline(sklearn_pipeline, features=features)
        sql = orbital.export_sql(
            "data", parsed_pipeline, dialect=dialect, separate_trees=separate_trees
        )

        test_data = pd.DataFrame(X_train, columns=nm_cols)
        sql_results = execute_sql(sql, conn, dialect, test_data)

        # RandomForest should work correctly: probabilities should sum to 1
        prob_0 = sql_results["output_probability.0"].to_numpy()
        prob_1 = sql_results["output_probability.1"].to_numpy()
        prob_sums = prob_0 + prob_1
        np.testing.assert_allclose(
            prob_sums,
            1.0,
            rtol=1e-6,
            atol=1e-6,
            err_msg="RandomForest: Probabilities don't sum to 1.0 - unexpected bug!",
        )

        # RandomForest probabilities should match sklearn exactly
        sklearn_prob_0 = sklearn_proba[:, 0]  # Class 0 probabilities
        sklearn_prob_1 = sklearn_proba[:, 1]  # Class 1 probabilities
        np.testing.assert_allclose(
            prob_0,
            sklearn_prob_0,
            rtol=1e-4,
            atol=1e-4,
            err_msg="RandomForest: Class 0 probabilities don't match sklearn",
        )

        np.testing.assert_allclose(
            prob_1,
            sklearn_prob_1,
            rtol=1e-4,
            atol=1e-4,
            err_msg="RandomForest: Class 1 probabilities don't match sklearn",
        )

        # RandomForest predictions should match sklearn
        sql_predictions = sql_results["output_label"].to_numpy()
        np.testing.assert_array_equal(
            sql_predictions,
            sklearn_predictions,
            err_msg="RandomForest: Predictions don't match sklearn",
        )

    def test_decision_tree_binary_classification_post_transform_check(
        self, db_connection, separate_trees
    ):
        """Test DecisionTree binary classification works correctly because DecisionTree uses post_transform="NONE"."""
        conn, dialect = db_connection

        # Create mock binary classification data
        X, y = make_classification(n_samples=100, n_features=20, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        sklearn_pipeline = Pipeline(
            [
                (
                    "preprocess",
                    ColumnTransformer(
                        [("scaler", StandardScaler(with_std=False), [0, 1, 2])],
                        remainder="passthrough",
                    ),
                ),
                ("dt", DecisionTreeClassifier(max_depth=5, random_state=42)),
            ]
        )

        sklearn_pipeline.fit(X_train, y_train)
        sklearn_proba = sklearn_pipeline.predict_proba(X_train)
        sklearn_predictions = sklearn_pipeline.predict(X_train)

        n_cols = len(X_train[0])
        nm_cols = [f"var_{i}" for i in range(n_cols)]
        features = {n: types.DoubleColumnType() for n in nm_cols}

        parsed_pipeline = orbital.parse_pipeline(sklearn_pipeline, features=features)
        sql = orbital.export_sql(
            "data", parsed_pipeline, dialect=dialect, separate_trees=separate_trees
        )

        test_data = pd.DataFrame(X_train, columns=nm_cols)
        sql_results = execute_sql(sql, conn, dialect, test_data)

        # DecisionTree should work correctly: probabilities should sum to 1
        prob_0 = sql_results["output_probability.0"].to_numpy()
        prob_1 = sql_results["output_probability.1"].to_numpy()
        prob_sums = prob_0 + prob_1
        np.testing.assert_allclose(
            prob_sums,
            1.0,
            rtol=1e-6,
            atol=1e-6,
            err_msg="DecisionTree: Probabilities don't sum to 1.0 - unexpected bug!",
        )

        # DecisionTree probabilities should match sklearn exactly
        sklearn_prob_0 = sklearn_proba[:, 0]  # Class 0 probabilities
        sklearn_prob_1 = sklearn_proba[:, 1]  # Class 1 probabilities
        np.testing.assert_allclose(
            prob_0,
            sklearn_prob_0,
            rtol=1e-4,
            atol=1e-4,
            err_msg="DecisionTree: Class 0 probabilities don't match sklearn",
        )

        np.testing.assert_allclose(
            prob_1,
            sklearn_prob_1,
            rtol=1e-4,
            atol=1e-4,
            err_msg="DecisionTree: Class 1 probabilities don't match sklearn",
        )

        # DecisionTree predictions should match sklearn
        sql_predictions = sql_results["output_label"].to_numpy()
        np.testing.assert_array_equal(
            sql_predictions,
            sklearn_predictions,
            err_msg="DecisionTree: Predictions don't match sklearn",
        )

    def test_gradient_boosting_multiclass_classification_post_transform_check(
        self, iris_data, db_connection, separate_trees
    ):
        """Test that GradientBoosting multi-class classification works correctly with SOFTMAX post-transform."""
        conn, dialect = db_connection

        # Use iris dataset for multi-class classification (3 classes)
        df, feature_names = iris_data

        # Create pipeline with GradientBoosting multi-class classifier
        sklearn_pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "gbm",
                    GradientBoostingClassifier(
                        n_estimators=5, max_depth=3, random_state=42
                    ),
                ),
            ]
        )

        X = df[feature_names]
        y = df["target"]
        sklearn_pipeline.fit(X, y)
        sklearn_proba = sklearn_pipeline.predict_proba(X)
        sklearn_predictions = sklearn_pipeline.predict(X)

        features = {fname: types.FloatColumnType() for fname in feature_names}
        parsed_pipeline = orbital.parse_pipeline(sklearn_pipeline, features=features)
        sql = orbital.export_sql(
            "data", parsed_pipeline, dialect=dialect, separate_trees=separate_trees
        )

        test_data = df[feature_names]
        sql_results = execute_sql(sql, conn, dialect, test_data)

        # Multi-class GBM with SOFTMAX should work correctly: probabilities should sum to 1
        prob_0 = sql_results["output_probability.0"].to_numpy()
        prob_1 = sql_results["output_probability.1"].to_numpy()
        prob_2 = sql_results["output_probability.2"].to_numpy()
        prob_sums = prob_0 + prob_1 + prob_2
        np.testing.assert_allclose(
            prob_sums,
            1.0,
            rtol=1e-4,
            atol=1e-4,
            err_msg="Multi-class GBM: Probabilities don't sum to 1.0 - SOFTMAX post-transform bug!",
        )

        # Multi-class GBM probabilities should match sklearn exactly
        sklearn_prob_0 = sklearn_proba[:, 0]  # Class 0 probabilities
        sklearn_prob_1 = sklearn_proba[:, 1]  # Class 1 probabilities
        sklearn_prob_2 = sklearn_proba[:, 2]  # Class 2 probabilities
        np.testing.assert_allclose(
            prob_0,
            sklearn_prob_0,
            rtol=1e-4,
            atol=1e-4,
            err_msg="Multi-class GBM: Class 0 probabilities don't match sklearn",
        )
        np.testing.assert_allclose(
            prob_1,
            sklearn_prob_1,
            rtol=1e-4,
            atol=1e-4,
            err_msg="Multi-class GBM: Class 1 probabilities don't match sklearn",
        )
        np.testing.assert_allclose(
            prob_2,
            sklearn_prob_2,
            rtol=1e-4,
            atol=1e-4,
            err_msg="Multi-class GBM: Class 2 probabilities don't match sklearn",
        )

        # Multi-class GBM predictions should match sklearn
        sql_predictions = sql_results["output_label"].to_numpy()
        np.testing.assert_array_equal(
            sql_predictions,
            sklearn_predictions,
            err_msg="Multi-class GBM: Predictions don't match sklearn",
        )


@pytest.mark.parametrize(
    "dtype,column_type",
    [(np.float64, types.DoubleColumnType()), (np.float32, types.FloatColumnType())],
)
def test_value_equal_to_float32_threshold(db_connection, dtype, column_type):
    """A value that rounds to the float32 threshold takes the true branch.

    The model splits at float32(19.65) = 19.649999618530273. The double 19.65
    is larger than that, but the model compares it as float32, so it goes left.
    """
    conn, dialect = db_connection
    model = DecisionTreeRegressor(max_depth=1).fit([[19.0], [20.3]], [0.0, 1.0])
    data = pd.DataFrame({"x": np.array([19.0, 19.65, 20.3], dtype=dtype)})

    parsed_pipeline = orbital.parse_pipeline(
        Pipeline([("tree", model)]), features={"x": column_type}
    )
    sql = orbital.export_sql("data", parsed_pipeline, dialect=dialect)
    sql_results = execute_sql(sql, conn, dialect, data)

    np.testing.assert_array_equal(model.predict(data), [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(sql_results.values.flatten(), [0.0, 0.0, 1.0])


@pytest.mark.parametrize("threshold", [19.65, 1.5, -2.25, 1e-30])
@pytest.mark.parametrize(
    "mode,compare",
    [
        ("BRANCH_LEQ", operator.le),
        ("BRANCH_LT", operator.lt),
        ("BRANCH_GTE", operator.ge),
        ("BRANCH_GT", operator.gt),
    ],
)
def test_float32_split_threshold(threshold, mode, compare):
    """Doubles around the adjusted threshold split as they would in float32."""
    float32_threshold = np.float32(threshold)
    bound = float32_split_threshold(float(float32_threshold), mode)
    for value in (np.nextafter(bound, -np.inf), bound, np.nextafter(bound, np.inf)):
        assert compare(value, bound) == compare(np.float32(value), float32_threshold)


class TestSeparateTreesColumnLayout:
    """The separate_trees layout must not emit columns that compute nothing.

    Ensembles that fit one tree per class per iteration (multiclass GBM, and
    XGBoost multiclass) leave each tree's votes for the other classes at a
    constant zero. Materialising those wastes SQL size and parallel slots, so
    only genuinely computed votes get a column.
    """

    def test_multiclass_gbm_skips_constant_votes(self, iris_data):
        """A 3-class GBM emits one column per tree, not one per tree and class."""
        df, feature_names = iris_data

        n_estimators = 4
        sklearn_pipeline = Pipeline(
            [
                (
                    "gbm",
                    GradientBoostingClassifier(
                        n_estimators=n_estimators, max_depth=2, random_state=0
                    ),
                )
            ]
        )
        X = df[feature_names]
        sklearn_pipeline.fit(X, df["target"])

        features = {fname: types.FloatColumnType() for fname in feature_names}
        parsed_pipeline = orbital.parse_pipeline(sklearn_pipeline, features=features)
        sql = orbital.export_sql(
            "data", parsed_pipeline, dialect="duckdb", separate_trees=True
        )

        constant, computed = tree_columns(sql)
        assert constant == []
        # sklearn fits one tree per class per boosting iteration.
        assert len(computed) == n_estimators * 3

    def test_stump_only_ensemble_emits_no_tree_columns(self, iris_data):
        """When every tree folds to a constant there is nothing worth preserving."""
        df, feature_names = iris_data

        sklearn_pipeline = Pipeline(
            [
                (
                    "gbm",
                    GradientBoostingRegressor(
                        n_estimators=3,
                        max_depth=1,
                        min_samples_leaf=len(df),
                        random_state=0,
                    ),
                )
            ]
        )
        X = df[feature_names]
        sklearn_pipeline.fit(X, df["target"])
        expected = sklearn_pipeline.predict(X)

        features = {fname: types.FloatColumnType() for fname in feature_names}
        parsed_pipeline = orbital.parse_pipeline(sklearn_pipeline, features=features)
        sql = orbital.export_sql(
            "data", parsed_pipeline, dialect="duckdb", separate_trees=True
        )

        constant, computed = tree_columns(sql)
        assert constant == []
        assert computed == []

        conn = duckdb.connect(":memory:")
        try:
            sql_results = execute_sql(sql, conn, "duckdb", df[feature_names])
        finally:
            conn.close()
        np.testing.assert_allclose(
            sql_results.values.flatten(), expected.flatten(), rtol=1e-6, atol=1e-6
        )
