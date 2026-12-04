# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "shap==0.49.1",
# ]
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT COUNT(*) FROM training.to6_challenge4_inputs.new_returns

# COMMAND ----------

from pathlib import Path
import json

# This notebook's own folder, found when the cell runs: no path is typed, so none is saved.
notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
task_root = Path("/Workspace" + notebook_path).parent
assert (task_root / "CHALLENGE.md").is_file(), "Check the Git folder path"
practice_result = spark.sql("SELECT 1 AS connection_check").first().asDict()
assert practice_result == {"connection_check": 1}
(task_root / "outputs").mkdir(exist_ok=True)
(task_root / "outputs/connection-practice.json").write_text(
    json.dumps(practice_result) + "\n", encoding="utf-8"
)

# COMMAND ----------

# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# DBTITLE 1,Count exam_result values, 2020-2022
# Outcome 1: count the label's values in the training years, 2020-2022 (rule 5).
# Rule 4: NULL means the examination had not closed; it is neither outcome.
from pyspark.sql import functions as F

closed = spark.table(CLOSED_TABLE)
train_years = closed.filter(F.col("tax_year").between(2020, 2022))

label_counts = (
    train_years.groupBy(F.coalesce(F.col("exam_result"), F.lit("NULL (not closed)")).alias("exam_result"))
    .count()
    .orderBy(F.desc("count"))
)
display(label_counts)

# COMMAND ----------

# DBTITLE 1,Majority-class baseline accuracy
# Baseline: the share of closed 2020-2022 returns that hold the majority value.
# Every candidate must beat this accuracy. NULLs are left out (rule 4).
train_closed = train_years.filter(F.col("exam_result").isNotNull())
majority = train_closed.groupBy("exam_result").count().orderBy(F.desc("count")).first()
BASELINE_ACCURACY = majority["count"] / train_closed.count()

print(f"Majority value: {majority['exam_result']!r} ({majority['count']} of {train_closed.count()} closed returns)")
print(f"BASELINE_ACCURACY = {BASELINE_ACCURACY:.4f}")

# COMMAND ----------

# DBTITLE 1,Create features_train
# features_train: 2020-2022 returns with a closed result (rules 4 and 5).
# Left out: filer_zip (rule 2, where the filer lives), posted_adjustment_amt (written when a case closes,
# so it leaks the result; rule 1), synthetic_group (rule 3). exam_result is kept as the label.
# NULLs in withholding_amt are kept so a missing amount stays different from a true zero.
FEATURES_TRAIN = f"{OUTPUT_SCHEMA}.features_train"
EXCLUDED_COLUMNS = ["filer_zip", "posted_adjustment_amt", "synthetic_group"]

features_train = (
    closed.filter(F.col("tax_year").between(2020, 2022) & F.col("exam_result").isNotNull())
    .drop(*EXCLUDED_COLUMNS)
)
features_train.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(FEATURES_TRAIN)
print(f"Wrote {FEATURES_TRAIN}")

# COMMAND ----------

# DBTITLE 1,Verify features_train
# Check the saved table against what it should hold.
saved = spark.table(FEATURES_TRAIN)
expected_columns = ["return_id", "tax_year", "wages_amt", "wages_prior_year_amt", "agi_amt", "deduction_amt",
                    "total_tax_amt", "withholding_amt", "prior_year_amended", "exam_result"]
assert saved.columns == expected_columns, saved.columns

check = saved.agg(
    F.count("*").alias("rows"),
    F.sum(F.col("exam_result").isNull().cast("int")).alias("null_label"),
    F.min("tax_year").alias("min_year"),
    F.max("tax_year").alias("max_year"),
    F.sum(F.col("withholding_amt").isNull().cast("int")).alias("withholding_null"),
    F.sum((F.col("withholding_amt") == 0).cast("int")).alias("withholding_zero"),
).first()
source_withholding_null = train_closed.filter(F.col("withholding_amt").isNull()).count()

assert check["rows"] == train_closed.count()
assert check["null_label"] == 0
assert (check["min_year"], check["max_year"]) == (2020, 2022)
assert check["withholding_null"] == source_withholding_null
print(f"features_train checks passed: {check['rows']} rows, {len(saved.columns)} columns")

# COMMAND ----------

# DBTITLE 1,Outcome 1 summary
# MAGIC %md
# MAGIC ### Outcome 1: what the label records and the accuracy to beat
# MAGIC **Label.** `exam_result` is the group's recorded result of a *closed* examination, written by the case records when the examination closes: `change` or `no change`. NULL means the examination had not closed when the extract was made; under rule 4 it is neither outcome and is never trained on or scored. Source: `training.to6_challenge4_inputs.closed_returns`.
# MAGIC
# MAGIC **Counts before training (tax years 2020-2022, 2,150 rows):** no change 1,808, change 192, NULL 150.
# MAGIC
# MAGIC **Baseline.** The majority class in the 2,000 closed 2020-2022 returns is `no change` (1,808 of 2,000), so **every candidate must beat accuracy 0.904** (`BASELINE_ACCURACY`). That baseline never flags a single change, so accuracy alone can't choose the list. Outcome 4 judges the errors that matter to the group.
# MAGIC
# MAGIC **features_train** (`training.to6_c4_dbbd558d0c45.features_train`): the 2,000 closed 2020-2022 returns. It drops `filer_zip`, `posted_adjustment_amt` and `synthetic_group` and keeps `exam_result` as the label. `withholding_amt` keeps its 157 NULLs apart from its 92 true zeros.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

# DBTITLE 1,Choose features and handle empty amounts
# Outcome 2: what the model may learn from (rules 1 to 3).
# Only withholding_amt has empty amounts (closed_returns and new_returns). The amount columns can also hold true zeros
# (e.g. withholding_amt, total_tax_amt). A 0/1 flag keeps "missing" apart from "zero": the empty amount is filled with 0
# and withholding_amt_missing = 1 marks it. The fill is a constant, not fitted to any data, so 2023 never shapes it (rule 5).
AMOUNT_FEATURES = ["wages_amt", "wages_prior_year_amt", "agi_amt", "deduction_amt", "total_tax_amt", "withholding_amt"]
FEATURES = AMOUNT_FEATURES + ["withholding_amt_missing", "prior_year_amended"]
LEFT_OUT = ["return_id", "tax_year", "filer_zip", "posted_adjustment_amt", "synthetic_group", "exam_result"]


def prepare_features(df):
    """Same steps for 2020-2022, 2023 and 2024: add the missing flag, then fill the empty amount."""
    return (
        df.withColumn("withholding_amt_missing", F.col("withholding_amt").isNull().cast("int"))
        .withColumn("withholding_amt", F.coalesce(F.col("withholding_amt"), F.lit(0.0)))
    )


train_features = prepare_features(spark.table(FEATURES_TRAIN))

# Check: every feature is present and none is empty; missing and true zero stay apart.
assert all(c in train_features.columns for c in FEATURES)
check = train_features.agg(
    *[F.sum(F.col(c).isNull().cast("int")).alias(f"{c}_null") for c in FEATURES],
    F.sum("withholding_amt_missing").alias("missing_flagged"),
    F.sum(((F.col("withholding_amt") == 0) & (F.col("withholding_amt_missing") == 0)).cast("int")).alias("true_zero"),
).first()
assert all(check[f"{c}_null"] == 0 for c in FEATURES)
print(f"Features ({len(FEATURES)}): {FEATURES}")
print(f"withholding_amt: {check['missing_flagged']} missing (flag = 1), {check['true_zero']} true zeros (flag = 0)")

# COMMAND ----------

# DBTITLE 1,Outcome 2 feature defense
# MAGIC %md
# MAGIC ### Outcome 2: features kept, and why
# MAGIC Every feature kept is known when a new return is scored, before anyone selects it (rule 1).
# MAGIC
# MAGIC | Feature | Source field | Reason | Timing |
# MAGIC | --- | --- | --- | --- |
# MAGIC | `wages_amt` | Form 1040 body: wages | income level the tax is figured on | when filed |
# MAGIC | `wages_prior_year_amt` | previous year's Form 1040 body: wages | a jump from last year's wages can mean unreported or misstated income | previous year's return, before this one |
# MAGIC | `agi_amt` | Form 1040 body: adjusted gross income | income after adjustments; a gap from wages points to other income or adjustments | when filed |
# MAGIC | `deduction_amt` | Form 1040 body: standard or itemized deduction | large deductions are a common source of change | when filed |
# MAGIC | `total_tax_amt` | Form 1040 body: total tax | the tax the filer reported, which an examination may change | when filed |
# MAGIC | `withholding_amt` | Form 1040 body: federal tax withheld | withholding out of line with tax or wages can mean a misstated return | when filed |
# MAGIC | `withholding_amt_missing` | made from `withholding_amt` (1 = the extract holds no amount) | keeps a missing amount apart from a true zero (it is filled with 0, flagged 1) | when filed |
# MAGIC | `prior_year_amended` | group's filing records: 1 if the previous year's return was amended | a filer who corrected last year may have errors this year | before this year's return is filed |
# MAGIC
# MAGIC **Left out:** `return_id` (a key, no signal), `tax_year` (2024 lies outside the training years, so the model can't learn from it), `filer_zip` (where the filer lives, rule 2), `posted_adjustment_amt` (written when a case closes, so it leaks the result, rule 1), `synthetic_group` (rule 3), `exam_result` (the label).

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# Your work here.

# COMMAND ----------

# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# Your work here.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# Your work here.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------

# Your work here.