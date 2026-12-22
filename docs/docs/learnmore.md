# Learn More

Orbital is made by three primary components, which are usually
performed in sequence:

- The pipeline parser
- The translator
- The optimizer

## The Pipeline Parser

When [orbital.parse_pipeline][] is invoked, the SciKit-Learn pipeline is parsed
and converted to a tree of steps. PyTorch models can be parsed the same way
with [orbital.parse_pytorch_model][] and XGBoost models with
[orbital.parse_xgboost_model][]. Each step depends on some input variables,
some constants, emits one or more output variables and has attributes.

### Input Features

As SciKit pipelines don't provide an easy way to inspect all the features that
are required to process the pipeline, the parsing process also requires the
schema of the table the pipeline applies to. You don't have to provide the full
table schema, providing only the columns that constitute the input features on
which the pipeline was originally fitted is sufficient.

The Input features are provided via a `FeatureTypes` dictionary, which is a
normal dictionary mapping column names to [orbital.types][] column types.

```python
{
    "sepal_length": orbital.types.DoubleColumnType(),
    "sepal_width": orbital.types.DoubleColumnType(),
    "petal_length": orbital.types.DoubleColumnType(),
    "petal_width": orbital.types.DoubleColumnType(),
}
```

It has to be noted that as something like `X.Y` is confusing as a reference
in SQL (without futher context is not possible to understand if it refers
to `Y` of table `X` or to a column actually named `X.Y`), thus all column names
are required to avoid dots. This is usually not a problem as columns
in SQL tables are rarely named with dots, but you might have to pay more
attention when fitting the pipeline as the input features must have the same
names of the database columns or SQL translation will fail.

For example for the `sepal` dataset when accessed via SciKit-Learn, 
the fields are all named `sepal.length`, `sepal.width`, and so on... 
this means that before they can be used they must
be renamed to `sepal_length`, `sepal_width` and so on...

### Pipeline Steps

A previously mentioned, a pipeline in Orbital is made of multiple steps
that receive input variables and emit output variables.

More simple pipelines can be seen as a sequence of steps, each step receiving
an input from the previous step and sending an output to the next step.

But more complex pipelines might have steps are a tree, where each steps
has children that are the steps that consume its output variables as their input.

For example a linear regression might look like:

```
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
```

The `Sub` step **receives as input a variable** named `merged_columns`, the variable might come
from a previous step or from the initial set of features.

It also has **a constant input**, the list of values that have to be substracted to each column
in the `merged_columns` variable.

At the end of the step, we will emit a new variable `variable1`, which is the result of
executing that step. In the final resulting SQL you won't find all intermediate output variables.

In most cases those variables are collapsed into SQL expressions and won't be visible in the final SQL,
the only variables you will recognize in the final SQL are the initial inputs and the final outputs.
The SQL might nonetheless create other intermediate columns that it needs to reuse, but those
won't appear in the final results of the query.

Each variable could be a single column or a [orbital.translation.variables.ValueVariablesGroup][],
as a user we will never deal with variable groups, those are exclusively created by intermediate steps
during the translation phase of the Pipeline.

Steps can also have one or more attributes. Those usually configure the step and inform it
of how it should execute when multiple possibilities are available.

For example a `OneHotEncoder` step will have the name of the categories as an attribute

```
    petal_width_cat01out=OneHotEncoder(
      inputs: petal_width_cat01,
      attributes: 
        cats_strings=['narrow', 'wide']
        zeros=1
    )
```

and will emit new variable group where each member of the group is a variable that represents
one of the categories as `1` and `0`.

## Translator

The translator is in charge of accepting a [orbital.ast.ParsedPipeline][] and converting it to
an expression that can then be compiled to one of the supported SQL dialects.

The conversion happens step by step, so each step type has its own translator and generally steps
are not aware of the steps preceding and following them. This allows to keep the implementation
simple and contributing new steps straightfoward. Nonetheless, steps will take care of
"persisting" variables that are commonly reused in future steps. For example a `OneHotEncode`
step will generate an intermediate column for each encoded category, because it can take
for granted that the encoded columns will be used in a future step (otherwise there would
be no reason to encode them at all.)

Typically as users we won't see that intermediate expression, as the [orbital.export_sql][]
function takes care of directly converting it to SQL in the provided dialect:

```python
sql = orbital.export_sql("TABLE_NAME", orbital_pipeline, dialect="duckdb")
```

The conversion of the intermediate expression to SQL happens via [SQLGlot](https://sqlglot.com/sqlglot.html)
and thus the supported dialects are those supported by SQLGlot itself.

At the moment the dialects that are actively tested and verified by the *Continuous Integration*
are `sqlite`, `duckdb` and `postgres` so those should be fairly solid, during the course of
time more dialects will be added. This does not mean that you can't use other dialects,
it simply means that we currently don't test for them and thus we can't guarantee they will work
out of the box.

For a complete list of the available dialects refer to [SQLGlot Dialects](https://sqlglot.com/sqlglot/dialects.html),
to use them with Orbital you can simply provide their name as a lowercase string to the
`export_sql` function.

## Optimizer

Orbital has two different optimizers in place:

- Orbital Pipeline->Expression optimzer
- SQLGlot Expression->SQL optimizer.

### Pipeline to Expression Optimizer

The pipeline to expression optimizer is built into Orbital itself,
and is always active. It takes care of producing expressions that
minimize the amount of operations that a Pipeline requires.

It takes care of folding constants, precomputing operations at compile time,
avoiding `CASE WHEN` statements or `CAST` when possible.

The `Pipeline->Expression` optimizer is invoked directly by the
step translators when they are aware of possible optimizations,
thus it doesn't involve a second pass over the expression.
But this means that its up to developers implementing the steps
to properly invoke the optimizer.

This optimizer cannot be disabled, disabling it can easily lead to 
SQL queries that are too big for your database SQL parser to understand
and execute. Or it can even cause OOMs to the machine compiling the
SQL itself.

For example compiling and running a Gradient Boosted Tree with Orbital
usually takes tens of seconds and takes around 500Mb-1Gb of memory, but
when the `Pipeline->Expression` optimizer is disabled it will take tens of minutes and
will spike to 20-24Gb of consumed ram, thus making the compile process
not viable.

Disabling this optimizer is only meant for debugging reasons, and thus
is not exposed to end users.

### Expression to SQL Optimizer

This is based one the [SQLGlot optimizer](https://sqlglot.com/sqlglot/optimizer/optimizer.html#optimize)
and given an existing expression it takes care of optimizing the SQL itself.

Using it leads to smaller and faster SQL, but it's not perfect and can
sometimes choke on more complex queries. 

If compiling to SQL gets stuck you can try to disable the SQL optimizer
by passing `optimize=False` to [orbital.export_sql][].

We can take as an example the following query resulting from a Linear Regression,
as it's easy to immediately notice the impact of the optimizer:

```sql
SELECT (("t0"."sepal_length" - 5.843333333333334) * -0.11190585392686306) + 0 + (("t0"."sepal_width" - 3.0573333333333337) * -0.04007948649493375) + (("t0"."petal_length" - 3.7580000000000005) * 0.22864502724212313) + (("t0"."petal_width" - 1.1993333333333336) * 0.6092520541197893) + 1.0000000000000002 AS "variable" FROM "DATA_TABLE" AS "t0"
```

You can notice that `+ 0` operation in the SQL generated by the translator.
Enabling the Optimizer takes care of a few improvements, including getting
rid of that operation which is unecessary:

```sql
SELECT ("t0"."sepal_length" - 5.843333333333334) * -0.11190585392686306 + ("t0"."sepal_width" - 3.0573333333333337) * -0.04007948649493375 + ("t0"."petal_length" - 3.7580000000000005) * 0.22864502724212313 + ("t0"."petal_width" - 1.1993333333333336) * 0.6092520541197893 + 1.0000000000000002 AS "variable" FROM "DATA_TABLE" AS "t0"
```

## Separate Trees

Tree ensembles such as Gradient Boosted Trees and Random Forests translate
each tree into a nested `CASE WHEN` expression. By default Orbital inlines
every tree into a single summed expression, which means a model with several
hundred trees becomes one very large `SELECT` expression of the form:

```sql
SELECT (CASE WHEN ... END) + (CASE WHEN ... END) + ... + BASE_SCORE AS "variable"
FROM "DATA_TABLE"
```

Columnar query engines evaluate each projected column independently and can
parallelise across them. A single monolithic summed expression hides that
parallelism behind one output column, so the engine cannot split the work
across threads.

Passing `separate_trees=True` to [orbital.export_sql][] (or
[orbital.translate.translate][]) changes the layout: each tree is materialised
as its own column in an inner subquery, and the outer query sums those columns
together with the base score. The shape becomes:

```sql
SELECT t1.tree_1 + t1.tree_2 + ... + BASE_SCORE AS "variable"
FROM (
    SELECT *,
        CASE WHEN ... END AS tree_1,
        CASE WHEN ... END AS tree_2,
        ...
    FROM "DATA_TABLE"
) t1
```

On columnar engines like DuckDB this can be significantly faster for ensembles
with hundreds of trees, because tree columns can be evaluated concurrently.
Row-oriented engines such as SQLite and PostgreSQL see no runtime difference
between the two layouts. The generated SQL grows by roughly 7%, which is why
the option defaults to `False`; enable it when targeting a columnar engine and
working with large ensembles.

```python
sql = orbital.export_sql(
    "DATA_TABLE",
    orbital_pipeline,
    dialect="duckdb",
    separate_trees=True,
)
```

## Neural Networks

Both scikit-learn's `MLPClassifier`/`MLPRegressor` and PyTorch models are
translated by the same steps once parsed, because both lower to the same
feed-forward primitives: a matrix multiplication and bias addition per
layer, followed by an activation (`ReLU`, `Sigmoid`, or `Tanh`), with
`Softmax` applied for multiclass classification outputs.

This covers feed-forward (fully-connected) networks for regression, binary
classification, and multiclass classification. Convolutional, recurrent,
attention, and embedding layers are not supported.

## XGBoost Models

XGBoost tree models can be parsed through two interfaces, which both give the
same predictions as XGBoost:

- [orbital.parse_xgboost_model][] accepts a model trained with `xgboost.train`
  (a `Booster`) or one of the estimators `XGBRegressor`, `XGBClassifier`,
  `XGBRFRegressor` and `XGBRFClassifier`. It only requires `xgboost`, a
  `Booster` does not need scikit-learn. The estimators do, as XGBoost itself
  requires scikit-learn to create them.
- [orbital.parse_pipeline][] accepts the estimators as the last step of a
  scikit-learn `Pipeline`.

Install it with `pip install orbital[xgboost]`, plus the `sklearn` extra to
parse pipelines.

### Supported Scope

Predictions match XGBoost for regression, binary classification and multiclass
classification, with probabilities, on `DOUBLE` and `REAL` columns, and for
models trained on pandas or numpy data, with early stopping, or with `dart`.
The supported tree boosters are `gbtree` and `dart`, with these objectives:

- Regression: `reg:squarederror`, `reg:absoluteerror`, `reg:quantileerror`
  (one quantile), `reg:logistic`, `count:poisson`, `reg:gamma`, `reg:tweedie`
- Classification: `binary:logistic`, `multi:softprob`, `multi:softmax`

Anything else is rejected when parsing, with an error naming what is not
supported, instead of risking SQL that predicts differently. This includes:

- `booster="gblinear"`, which is a linear model, not trees
- multiple outputs: multi-output regression, multi-label, several quantiles
  and `multi_strategy="multi_output_tree"`
- categorical features (`enable_categorical`)
- `XGBRanker`, ranking and survival objectives, and any other objective such
  as `binary:logitraw` or `binary:hinge`
- estimators with a `missing` value other than the default `NaN`
- XGBoost estimators nested in other estimators, such as an inner `Pipeline` or
  a meta-estimator

### Missing Values

Only SQL `NULL` is a missing value. A `NULL` feature follows the missing-value
direction of each split, as XGBoost does for `NaN` in Python. `NaN` stored in a
float column is not treated as missing, replace it with `NULL` before
querying.

### Features

When the features go straight into the model, that is a `Booster`, a bare
estimator or a `Pipeline` with only the estimator, they must all be of the
same type, as the model consumes a single input tensor. Features must be
provided in the order the model was trained on. When the model stores feature
names, which happens when it was trained on a pandas DataFrame, the names must
match too (a `.` in a trained name is provided as `_`, as orbital does not
accept dots). A pipeline with preprocessing accepts mixed types, such as string
columns for a `OneHotEncoder`.

A pipeline that preprocesses the features before XGBoost must declare its
numeric features as `DoubleColumnType`, which also works for `REAL` and integer
columns. The SQL then matches `pipeline.predict(X.astype("float64"))` for the
numeric columns of `X`. `predict()` on `float32` data, which is what a `REAL`
column usually loads as, can differ for rows close to a split, because
scikit-learn then rounds in `float32`. The preprocessing must not output a
sparse matrix, because XGBoost reads the missing entries of a sparse matrix as
missing values while SQL sees zeros. For a `ColumnTransformer` using a
`OneHotEncoder` pass `sparse_threshold=0` and `sparse_output=False`, then fit
the pipeline again.

### Early Stopping

An estimator predicts with the trees up to its `best_iteration`. A `Booster`
predicts with all its trees, even after early stopping, so parsing a `Booster`
matches `Booster.predict`. To restrict it to the best iteration, parse
`booster[: booster.best_iteration + 1]`.

### Classification Labels

A `Booster` stores no class names, so a classifier returns the labels `0` to
`n - 1`. `XGBClassifier` requires the same labels, encode string labels before
fitting.

### Precision

XGBoost stores leaf values as `float32`, so SQL and XGBoost agree up to
`float32` rounding, not bit for bit. Compare predictions with a tolerance, not
for equality.

## SQL Size Expectations

The size of the generated SQL depends on the type of model. Linear models
(Linear Regression, Logistic Regression, Lasso, Elastic Net) produce a few
lines of arithmetic, regardless of the number of features. Trees and tree
ensembles grow with the number of trees and their depth: a single decision
tree stays small, while a boosted ensemble with hundreds of trees can reach
hundreds of kilobytes of `CASE WHEN` expressions. Neural networks grow with
the number of layers and neurons: each layer is materialized as its own set
of columns, so growth is linear, but a network with a few hidden layers of
64-128 neurons can still produce SQL in the megabyte range.

Large statements take longer to generate and may hit statement-size limits
on some database engines, so for big ensembles and wide networks it is worth
checking the size of the generated SQL before deploying it.

