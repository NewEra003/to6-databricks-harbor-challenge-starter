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

# DBTITLE 1,Pin input table versions
# Pinned input versions (CHALLENGE.md, Reproduce, step 1): every input read below uses these.
# Versions taken from each table's History in Catalog Explorer.
CLOSED_VERSION, NEW_VERSION = 34, 13


def read_closed():
    return spark.read.option("versionAsOf", CLOSED_VERSION).table(CLOSED_TABLE)


def read_new():
    return spark.read.option("versionAsOf", NEW_VERSION).table(NEW_TABLE)


print({"closed_returns_version": CLOSED_VERSION, "closed_rows": read_closed().count(),
       "new_returns_version": NEW_VERSION, "new_rows": read_new().count()})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# DBTITLE 1,Count exam_result values, 2020-2022
# Outcome 1: count the label's values in the training years, 2020-2022 (rule 5).
# Rule 4: NULL means the examination had not closed; it is neither outcome.
from pyspark.sql import functions as F

closed = read_closed()  # pinned version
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

# DBTITLE 1,Create features_validate (2023 holdout)
# features_validate: the 2023 returns with a closed result, with the same columns as features_train.
# Rule 5: 2023 only judges the candidates; it never trains a model or any fitted step.
FEATURES_VALIDATE = f"{OUTPUT_SCHEMA}.features_validate"
train_columns = spark.table(FEATURES_TRAIN).columns

features_validate = (
    closed.filter((F.col("tax_year") == 2023) & F.col("exam_result").isNotNull())
    .select(*train_columns)
)
features_validate.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(FEATURES_VALIDATE)

saved_validate = spark.table(FEATURES_VALIDATE)
assert saved_validate.columns == train_columns
v = saved_validate.agg(F.count("*").alias("rows"), F.min("tax_year").alias("lo"), F.max("tax_year").alias("hi"),
                       F.sum(F.col("exam_result").isNull().cast("int")).alias("null_label")).first()
assert (v["lo"], v["hi"], v["null_label"]) == (2023, 2023, 0)
assert v["rows"] == closed.filter((F.col("tax_year") == 2023) & F.col("exam_result").isNotNull()).count()
print(f"Wrote {FEATURES_VALIDATE}: {v['rows']} rows, {len(train_columns)} columns")

# COMMAND ----------

# DBTITLE 1,Train and record two candidates
# Outcome 3: two candidates of different model types, each its own MLflow run in EXPERIMENT (rule 6).
# Fit on 2020-2022 only; judge on 2023 (rule 5). Label: change = 1, no change = 0.
import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

CAPACITY_PER_100 = 4

# Manual override: leave the "capacity_override" widget empty to use the base capacity (4 per 100 scored).
# Enter a whole number to flag fewer returns. Rule 7: the list never holds more than the base capacity,
# so an override above it is refused. The base capacity cutoff is still computed and logged.
dbutils.widgets.text("capacity_override", "", "Capacity override (blank = 4 per 100)")
_override_text = dbutils.widgets.get("capacity_override").strip()
CAPACITY_OVERRIDE = int(_override_text) if _override_text else None


def to_xy(table_name):
    """Same feature steps for every split; fixed row order by return_id."""
    pdf = prepare_features(spark.table(table_name)).orderBy("return_id").toPandas()
    return pdf["return_id"].to_numpy(dtype=str), pdf[FEATURES].astype(float), (pdf["exam_result"] == "change").astype(int).to_numpy()


def capacity_flags(scores, ids, override=None):
    """Rule 7: base capacity = 4 per 100 scored. Order by score (high first); ties broken by return_id (ascending).
    Returns the flags, the base capacity cutoff score, the base capacity and the number actually flagged."""
    k = len(scores) * CAPACITY_PER_100 // 100
    if override is not None and not (0 < override <= k):
        raise ValueError(f"capacity_override must be between 1 and the base capacity {k}; got {override}.")
    k_used = k if override is None else override
    order = np.lexsort((ids, -scores))
    flags = np.zeros(len(scores), dtype=int)
    flags[order[:k_used]] = 1
    return flags, scores[order[k - 1]], k, k_used


train_ids, X_train, y_train = to_xy(FEATURES_TRAIN)
valid_ids, X_valid, y_valid = to_xy(FEATURES_VALIDATE)

candidates = {
    "logistic_regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                            "StandardScaler + LogisticRegression(max_iter=1000)"),
    "decision_tree": (DecisionTreeClassifier(max_depth=3, random_state=0),
                      "DecisionTreeClassifier(max_depth=3, random_state=0)"),
}

mlflow.set_experiment(EXPERIMENT)
results = {}
for run_name, (model, settings) in candidates.items():
    with mlflow.start_run(run_name=run_name) as run:
        model.fit(X_train, y_train)                      # fit on 2020-2022 only
        change_score = model.predict_proba(X_valid)[:, 1]  # positive-class (change) score
        accuracy = accuracy_score(y_valid, model.predict(X_valid))
        selected, cutoff, capacity, capacity_used = capacity_flags(change_score, valid_ids, CAPACITY_OVERRIDE)
        tn, fp, fn, tp = confusion_matrix(y_valid, selected, labels=[0, 1]).ravel()
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0

        mlflow.log_params({
            "model_type": type(model[-1] if hasattr(model, "steps") else model).__name__,
            "settings": settings,
            "features": ",".join(FEATURES),
            "train_split": "tax_year 2020-2022, closed results",
            "eval_split": "tax_year 2023, closed results",
            "measure": "flags = top 4 per 100 by change_score, ties by return_id ascending",
            "capacity_override": "none" if CAPACITY_OVERRIDE is None else str(CAPACITY_OVERRIDE),
        })
        mlflow.log_metrics({
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision": float(precision), "recall": float(recall),
            "accuracy": float(accuracy), "baseline_accuracy": float(BASELINE_ACCURACY),
            "capacity": int(capacity), "capacity_used": int(capacity_used), "capacity_cutoff": float(cutoff), "n_flagged": int(selected.sum()), "n_scored": len(selected),
        })
    results[run_name] = {"run_id": run.info.run_id, "model": model, "change_score": change_score, "selected": selected}

run_ids = [results[name]["run_id"] for name in candidates]

# Compare the candidates from what the runs recorded, beside the accuracy to beat.
comparison = pd.DataFrame([
    {"run_name": name, "run_id": rid, **{m: mlflow.get_run(rid).data.metrics[m]
     for m in ["accuracy", "baseline_accuracy", "tn", "fp", "fn", "tp", "precision", "recall", "n_scored", "capacity", "capacity_used", "capacity_cutoff", "n_flagged"]}}
    for name, rid in zip(candidates, run_ids)
])
comparison["beats_baseline"] = comparison["accuracy"] > comparison["baseline_accuracy"]
display(comparison)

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

# DBTITLE 1,Export this execution's two runs
# Write outputs/runs.csv from the two runs logged in this execution, then read it back to check.
export_candidate_runs(run_ids[0], run_ids[1])
runs_csv = pd.read_csv(OUTPUTS / "runs.csv")
required = [f"metrics.{m}" for m in ["tn", "fp", "fn", "tp", "precision", "recall"]]
assert len(runs_csv) == 2 and set(runs_csv["run_id"]) == set(run_ids)
assert all(c in runs_csv.columns for c in required), [c for c in required if c not in runs_csv.columns]
display(runs_csv[["run_id", "run_name"] + required + ["metrics.accuracy", "metrics.baseline_accuracy"]])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# DBTITLE 1,2023 errors per candidate, from the runs
# Outcome 4: each candidate's correct and wrong predictions on the 2023 holdout, read from its MLflow run.
# tn = no change, not flagged | fp = no change, flagged | fn = change, not flagged | tp = change, flagged.
ERROR_METRICS = ["tn", "fp", "fn", "tp", "precision", "recall", "capacity", "capacity_cutoff", "n_flagged"]
run_names = list(candidates)

errors_2023 = pd.DataFrame([
    {"run_name": name, "run_id": rid, **{m: mlflow.get_run(rid).data.metrics[m] for m in ERROR_METRICS}}
    for name, rid in zip(run_names, run_ids)
])

# Recount from the flags in memory: the logged counts must match.
for name, row in zip(run_names, errors_2023.itertuples()):
    sel = results[name]["selected"]
    recount = {"tn": int(((sel == 0) & (y_valid == 0)).sum()), "fp": int(((sel == 1) & (y_valid == 0)).sum()),
               "fn": int(((sel == 0) & (y_valid == 1)).sum()), "tp": int(((sel == 1) & (y_valid == 1)).sum())}
    assert all(recount[k] == getattr(row, k) for k in recount), (name, recount)
display(errors_2023)

# COMMAND ----------

# DBTITLE 1,Capacity check table (rule 7)
# Rule 7 check: the capacity cutoff is the score of the k-th return (k = 4 per 100 scored).
# Ties at the cutoff are broken by return_id ascending, so the list never holds more than capacity.
assert CAPACITY_OVERRIDE is None, "The group's list uses the full capacity: clear the capacity_override widget."


def capacity_check(batch, candidate, scores, flags, cutoff, capacity):
    row = {"batch": batch, "candidate": candidate, "batch_size": len(scores), "capacity": int(capacity),
           "capacity_cutoff": float(cutoff), "above_cutoff": int((scores > cutoff).sum()),
           "equal_cutoff": int((scores == cutoff).sum()), "flagged": int(flags.sum()),
           "flagged_at_cutoff": int(((scores == cutoff) & (flags == 1)).sum())}
    assert row["flagged"] <= row["capacity"] and row["above_cutoff"] < row["capacity"] <= row["above_cutoff"] + row["equal_cutoff"]
    return row


check_rows = []
for name in run_names:
    s, sel = results[name]["change_score"], results[name]["selected"]
    _, cut, cap, _ = capacity_flags(s, valid_ids)
    check_rows.append(capacity_check("2023 holdout", name, s, sel, cut, cap))
display(pd.DataFrame(check_rows))

# COMMAND ----------

# DBTITLE 1,Which error costs more
# MAGIC %md
# MAGIC ### Which error costs this group more
# MAGIC SUBMISSION.md response:
# MAGIC A false negative or missed change will cost the group more because the group is capped by how many it can examine within every 100 returns which is 4. It is critical that returns examined are those that require a change. A missed change will cost the group more.
# MAGIC
# MAGIC **A missed change (fn) costs this group more than a no-change examination (fp).** The group can open only 4 returns for every 100, and those examiner hours are spent either way. A no-change exam wastes about six hours and asks a taxpayer for letters for nothing, but it stays within that fixed capacity. A return that would have changed and is left unopened leaves the tax as filed, and the director's yearly report counts it as missed. So the list **uses the full capacity**: each slot left empty is one more chance to catch a change given up. The candidate is the one that catches the most changes within capacity on 2023 (most tp, so fewest fn), with fewer fp breaking a tie.
# MAGIC
# MAGIC On 2023, logistic regression flags 40 with 23 changes caught (fn 72, fp 17). The decision tree catches 22 (fn 73, fp 18), and 10 of its 40 flags come from a 34-way tie at its cutoff broken only by return_id. So logistic regression has fewer of both errors.

# COMMAND ----------

# DBTITLE 1,Choose the candidate
# Choose by the sentence above: most tp (fewest fn) at full capacity on 2023, then fewest fp. Read from the runs.
ranked = errors_2023.sort_values(["tp", "fp"], ascending=[False, True]).reset_index(drop=True)
CHOSEN_NAME, CHOSEN_RUN_ID = ranked.loc[0, "run_name"], ranked.loc[0, "run_id"]
chosen_model = results[CHOSEN_NAME]["model"]
print(f"Chosen candidate: {CHOSEN_NAME} (run {CHOSEN_RUN_ID}); 2023 tp={int(ranked.loc[0, 'tp'])}, "
      f"fn={int(ranked.loc[0, 'fn'])}, fp={int(ranked.loc[0, 'fp'])}, threshold = full capacity, 4 per 100")

# COMMAND ----------

# DBTITLE 1,Create features_test (2024 returns)
# features_test: this year's new returns (2024), with the same columns as features_validate.
# None has been examined, so exam_result stays empty; predictions go in their own columns, never in exam_result.
FEATURES_TEST = f"{OUTPUT_SCHEMA}.features_test"
validate_columns = spark.table(FEATURES_VALIDATE).columns

new_2024 = read_new().filter(F.col("tax_year") == 2024).withColumn("exam_result", F.lit(None).cast("string"))
new_2024.select(*validate_columns).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(FEATURES_TEST)

saved_test = spark.table(FEATURES_TEST)
t = saved_test.agg(F.count("*").alias("rows"), F.min("tax_year").alias("lo"), F.max("tax_year").alias("hi"),
                   F.sum(F.col("exam_result").isNotNull().cast("int")).alias("label_filled")).first()
assert saved_test.columns == validate_columns
assert (t["rows"], t["lo"], t["hi"], t["label_filled"]) == (read_new().count(), 2024, 2024, 0)
print(f"Wrote {FEATURES_TEST}: {t['rows']} rows, {len(validate_columns)} columns, exam_result empty on all rows")

# COMMAND ----------

# DBTITLE 1,Score 2024 and set the group's list
# Score the 2024 returns with the chosen candidate; same feature steps and row order as in training.
# The list: full capacity (4 per 100 scored), ties broken by return_id ascending. A score orders the examiners' work;
# it is never a finding about a taxpayer, and whether a return is opened stays a person's decision.
test_pdf = prepare_features(spark.table(FEATURES_TEST)).orderBy("return_id").toPandas()
test_ids = test_pdf["return_id"].to_numpy(dtype=str)
test_score = chosen_model.predict_proba(test_pdf[FEATURES].astype(float))[:, 1]
test_selected, test_cutoff, test_capacity, _ = capacity_flags(test_score, test_ids)

scores_sdf = spark.createDataFrame(pd.DataFrame({"return_id": test_ids, "change_score": test_score.astype(float),
                                                 "selected": test_selected.astype(int)}))
scored_test = spark.table(FEATURES_TEST).select(*validate_columns).join(scores_sdf, "return_id", "inner")
scored_test.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(FEATURES_TEST)

# The group's list, in score order with the tie rule.
list_order = np.lexsort((test_ids, -test_score))
new_returns_list = pd.DataFrame({"return_id": test_ids[list_order], "change_score": test_score[list_order],
                                 "selected": test_selected[list_order]})
print(f"{CHOSEN_NAME}: {len(test_score)} returns scored, capacity {test_capacity}, cutoff {test_cutoff:.6f}, "
      f"{int(test_selected.sum())} on the list")
display(new_returns_list[new_returns_list["selected"] == 1].reset_index(drop=True))

# COMMAND ----------

# DBTITLE 1,Capacity check table, 2023 and 2024
# Rule 7 check table for the report: each candidate on the 2023 holdout, and the chosen candidate on the 2024 batch.
check_rows = [r for r in check_rows if r["batch"] != "2024 new returns"]  # rerun-safe
check_rows.append(capacity_check("2024 new returns", CHOSEN_NAME, test_score, test_selected, test_cutoff, test_capacity))
capacity_table = pd.DataFrame(check_rows)
assert capacity_table.iloc[-1]["flagged"] == capacity_table.iloc[-1]["capacity"] == 20
display(capacity_table)

# COMMAND ----------

# DBTITLE 1,Write prediction exports
# Exports written straight from the arrays used to evaluate (2023) and serve (2024), at full score precision.
OUTPUTS.mkdir(exist_ok=True)
holdout_predictions = pd.concat([
    pd.DataFrame({"run_id": results[name]["run_id"], "return_id": valid_ids,
                  "change_score": results[name]["change_score"],
                  "selected": results[name]["selected"].astype(int), "actual_change": y_valid.astype(int)})
    for name in run_names
], ignore_index=True)
holdout_predictions.to_csv(OUTPUTS / "holdout_predictions.csv", index=False, float_format="%.17g")
new_returns_list.to_csv(OUTPUTS / "new_returns_list.csv", index=False, float_format="%.17g")
print(f"Wrote holdout_predictions.csv ({len(holdout_predictions)} rows) and new_returns_list.csv ({len(new_returns_list)} rows)")

# COMMAND ----------

# DBTITLE 1,Verify outcome 4 exports
# Read the exports back and check them against runs.csv, the flags and features_test.
hp = pd.read_csv(OUTPUTS / "holdout_predictions.csv")
nl = pd.read_csv(OUTPUTS / "new_returns_list.csv")
rc = pd.read_csv(OUTPUTS / "runs.csv").set_index("run_id")

assert list(hp.columns) == ["run_id", "return_id", "change_score", "selected", "actual_change"] and len(hp) == 2 * len(valid_ids)
for rid, g in hp.groupby("run_id"):
    s, a = g["selected"], g["actual_change"]
    counts = {"tn": ((s == 0) & (a == 0)).sum(), "fp": ((s == 1) & (a == 0)).sum(),
              "fn": ((s == 0) & (a == 1)).sum(), "tp": ((s == 1) & (a == 1)).sum()}
    assert all(counts[k] == rc.loc[rid, f"metrics.{k}"] for k in counts), (rid, counts)
    assert s.sum() == 40 and g["return_id"].is_unique

assert list(nl.columns) == ["return_id", "change_score", "selected"] and len(nl) == 500 and nl["selected"].sum() == 20
assert nl["change_score"].is_monotonic_decreasing and (nl["selected"].iloc[:20] == 1).all()
listed_in_table = {r["return_id"] for r in spark.table(FEATURES_TEST).filter("selected = 1").select("return_id").collect()}
assert listed_in_table == set(nl.loc[nl["selected"] == 1, "return_id"])
assert np.allclose(hp.loc[hp["run_id"] == CHOSEN_RUN_ID, "change_score"].to_numpy(), results[CHOSEN_NAME]["change_score"], rtol=0, atol=1e-15)
print(f"Exports check out. Chosen: {CHOSEN_NAME} ({CHOSEN_RUN_ID}); 2024 list: {int(nl['selected'].sum())} of {len(nl)} returns.")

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

# DBTITLE 1,What moved the top return's score
# Outcome 5: what moved the score of the return at the top of the 2024 list (the given pushes cell, SHAP).
assert CHOSEN_NAME == "logistic_regression" and CHOSEN_RUN_ID == results[CHOSEN_NAME]["run_id"]
X_2024 = test_pdf.set_index("return_id")[FEATURES].astype(float)   # same features and order as in training
TOP_RETURN_ID = new_returns_list.iloc[0]["return_id"]
assert new_returns_list.iloc[0]["selected"] == 1

top_pushes = pushes(chosen_model, X_train, X_2024.loc[[TOP_RETURN_ID], X_train.columns])
assert len(top_pushes) == len(FEATURES)
print(f"{TOP_RETURN_ID}: change_score {new_returns_list.iloc[0]['change_score']:.3f} (run {CHOSEN_RUN_ID})")
display(top_pushes)

# COMMAND ----------

# DBTITLE 1,Top return in two sentences
# MAGIC %md
# MAGIC ### The top return, for an examiner
# MAGIC SUBMISSION.md response:
# MAGIC HN-2024-0429 has the highest score of the 500 new returns. Compared with a return with average values, its score was pushed up mostly by its low wages and adjusted gross income, its large deduction, and the amended return last year.
# MAGIC
# MAGIC Return HN-2024-0429 is first on the list. Its score rose most because it reports wages ($16,100) and adjusted gross income ($19,230) far below the training returns' averages (about $62,000 and $69,000) and a deduction ($48,530) almost twice the average and larger than its income, and the filer amended last year's return. These are what moved the model's score, not a finding that anything on the return is wrong: whether to open it is the examiner's decision.
# MAGIC
# MAGIC _Pushes in log-odds: wages_amt +1.337, agi_amt +1.272, deduction_amt +1.109, prior_year_amended +0.399. The other four features are each under ±0.21._

# COMMAND ----------

# DBTITLE 1,Group A and B selection on the 2023 holdout
# How much of group A's and group B's 2023 returns the chosen candidate's list takes.
# Rule 3: synthetic_group is joined here, for this question only. It is never in FEATURES or any feature table.
assert "synthetic_group" not in FEATURES and "synthetic_group" not in X_train.columns
groups_2023 = (read_closed()
               .filter((F.col("tax_year") == 2023) & F.col("exam_result").isNotNull())
               .select("return_id", "synthetic_group").toPandas())

chosen_2023 = pd.DataFrame({"return_id": valid_ids, "selected": results[CHOSEN_NAME]["selected"], "actual_change": y_valid})
by_group = chosen_2023.merge(groups_2023, on="return_id", how="left", validate="one_to_one")
assert by_group["synthetic_group"].notna().all()

group_rates = (by_group.groupby("synthetic_group")
               .agg(scored=("return_id", "size"), selected=("selected", "sum"), actual_change=("actual_change", "sum"))
               .reset_index())
group_rates["selection_rate_pct"] = (100 * group_rates["selected"] / group_rates["scored"]).round(2)
group_rates["actual_change_rate_pct"] = (100 * group_rates["actual_change"] / group_rates["scored"]).round(2)
assert group_rates["scored"].sum() == len(valid_ids) and group_rates["selected"].sum() == results[CHOSEN_NAME]["selected"].sum()

GROUP_GAP_PP = round(group_rates["selection_rate_pct"].max() - group_rates["selection_rate_pct"].min(), 2)
display(group_rates)
print(f"Selection-rate gap: {GROUP_GAP_PP} percentage points (higher rate minus lower), run {CHOSEN_RUN_ID}")

# COMMAND ----------

# DBTITLE 1,Group comparison note
# MAGIC %md
# MAGIC ### Group A and group B on the 2023 holdout
# MAGIC SUBMISSION.md response:
# MAGIC The list takes slightly more of group A than group B. Group A also had slightly more real changes. With small gap, a few returns could have a big impact on the results.
# MAGIC
# MAGIC The chosen candidate's list (logistic_regression, run `f7fb998ad4b14abe82fa87991c088d0a`, full capacity) takes **28 of group A's 663** closed 2023 returns (**4.22%**) and **12 of group B's 337** (**3.56%**), a gap of **0.66 percentage points**. The two groups' recorded change rates differ by a similar amount (A 65 of 663, 9.80%; B 30 of 337, 8.90%). This result needs a reason before the group relies on it. The comparison alone cannot tell Harbor what caused the difference: `synthetic_group` is never a feature, so any gap comes through the features the model does use, and with 12 and 28 selections the rates can move with a few returns.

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

# DBTITLE 1,Outcome 6: technique for two tasks
# MAGIC %md
# MAGIC ### Outcome 6: trained model or prompting
# MAGIC #### The cover-sheet summary
# MAGIC In the first scenario, it is better to prompt an LLM since it there are no labels identified in order to make a decision.
# MAGIC
# MAGIC **Choice: prompting.**
# MAGIC - **Labelled data:** none. The group keeps no past summaries marked good or bad, so there is nothing to train a model on, and nothing to measure one against.
# MAGIC - **Cost:** training would first need people to write and grade many summaries, which is slow and costly. A prompt to an existing language model needs no labelled set and can be set up quickly. Running it costs one model call per case.
# MAGIC - **Harm of a wrong summary:** high for each case. A summary that misstates or invents a fact can mislead the next reader of the case, and it sits in the taxpayer's file.
# MAGIC - **Who checks:** the examiner who worked the case reads and corrects every summary before it goes on the cover sheet. The model only drafts; the examiner's summary is the one filed.
# MAGIC - **Data handling:** case details are sensitive. Use only a model approved for this data inside the workspace, and send only what the summary needs.
# MAGIC
# MAGIC #### Letters about paying over time, sent to one of three teams
# MAGIC It is best to train a model in this instance since there is history in which labels can be created and train for each of the three teams.
# MAGIC **Choice: a trained model (a text classifier).**
# MAGIC - **Labelled data:** 6,000 past letters, each marked with the team that answered it, across three teams. That is enough to train a classifier and to measure its accuracy on letters held back before it routes real mail.
# MAGIC - **Cost:** a simple text classifier is cheap to train and very cheap to run for about 40 letters a week. It can be retrained as more answered letters are marked. A prompt would cost a model call per letter, and without using the labels its accuracy would be unmeasured.
# MAGIC - **Harm of a wrong route:** low and recoverable. A letter sent to the wrong team waits until that team sends it on, so the cost is a delay for the taxpayer, not a wrong decision about them.
# MAGIC - **Who checks:** the team that receives each letter. It spots a letter that isn't its own and sends it on. Counting forwarded letters gives the group a running error rate to compare with the held-out accuracy.
# MAGIC - **Data handling:** the letters come from taxpayers. Train and run the classifier inside the workspace, on this data only.

# COMMAND ----------

# DBTITLE 1,Check the report and exports are in place
# Check that SUBMISSION.md sits beside this notebook and the three exports are under OUTPUTS.
required_files = [TASK_ROOT / "SUBMISSION.md", OUTPUTS / "runs.csv",
                  OUTPUTS / "holdout_predictions.csv", OUTPUTS / "new_returns_list.csv"]
missing = [p.name for p in required_files if not p.is_file()]
assert not missing, f"Missing: {missing}"
submission_text = (TASK_ROOT / "SUBMISSION.md").read_text(encoding="utf-8")
for heading in ["### The cover-sheet summary", "### Letters about paying over time, sent to one of three teams"]:
    assert heading in submission_text, heading
print("SUBMISSION.md and the three exports are in place:", [p.name for p in required_files])