# Report to the Harbor examination group

Complete this file in Databricks, at the root of your public fork of the Harbor starter. Keep its README.md as the task's navigation page. Write for the group's
manager; name the notebook section or export that holds each number. To hand in, commit and
push this file, `notebook.py` and your exports in `outputs/` to your fork's `main`, then submit
your fork's base URL, `main` and the final commit SHA in Classroom
([START_HERE.md](START_HERE.md), step 4).

## The group's result

- **What the label records:** `exam_result` is the group's recorded result of a closed examination, written by the case records when the examination closes: `change` or `no change`. An empty value means the examination had not closed when the extract was made. Under rule 4 it is neither outcome, so those returns are never trained on or scored.
- **Counts before training (tax years 2020 to 2022, 2,150 returns):** no change 1,808, change 192, empty (not closed) 150.
- **Accuracy every candidate must beat: 0.904.** This is the share of the 2,000 closed 2020 to 2022 returns that hold the majority value, `no change` (1,808 of 2,000). A rule that always predicts `no change` never flags a change, so accuracy alone can't choose the list.

## What the model learns from

Every feature kept is known when a new return is scored, before anyone selects it (rule 1).

| Feature | Source field | Reason | Timing |
| --- | --- | --- | --- |
| `wages_amt` | Form 1040 body: wages | the income level the tax is figured on | when filed |
| `wages_prior_year_amt` | previous year's Form 1040 body: wages | a jump from last year's wages can point to unreported or misstated income | previous year's return, before this one |
| `agi_amt` | Form 1040 body: adjusted gross income | income after adjustments; a gap from wages points to other income or adjustments | when filed |
| `deduction_amt` | Form 1040 body: standard or itemized deduction | large deductions are a common source of change | when filed |
| `total_tax_amt` | Form 1040 body: total tax | the tax the filer reported, which an examination may change | when filed |
| `withholding_amt` | Form 1040 body: federal tax withheld | withholding out of line with tax or wages can point to a misstated return | when filed |
| `withholding_amt_missing` | made from `withholding_amt` (1 = the extract holds no amount) | keeps a missing amount apart from a true zero | when filed |
| `prior_year_amended` | the group's filing records: 1 if the previous year's return was amended | a filer who corrected last year may have errors this year | before this year's return is filed |

**Left out:** `return_id` (a key), `tax_year` (2024 is outside the training years), `filer_zip` (where the filer lives, rule 2), `posted_adjustment_amt` (written when a case closes, so it gives away the result, rule 1), `synthetic_group` (rule 3), `exam_result` (the label).

**Empty amounts:** only `withholding_amt` has empty amounts, in both `closed_returns` and `new_returns`. `prepare_features()` sets `withholding_amt_missing = 1` where the amount is empty, then fills the amount with 0. In the training returns that gives 157 missing amounts (flag 1) and 92 true zeros (flag 0). The fill is a fixed 0, not learned from the data, so the 2023 returns never shape it. The same steps run on 2020 to 2022, 2023 and 2024.

## Two candidates, from the record

Both candidates were trained on the 2,000 closed 2020 to 2022 returns (`features_train`) and judged on the 1,000 closed 2023 returns (`features_validate`). Each is its own MLflow run in the task's experiment. Each run recorded its settings, features, train and evaluation split and measure as parameters. Its metrics are `tn`, `fp`, `fn`, `tp`, `precision` and `recall` for its final 2023 flags (top 4 per 100 by change score, ties by `return_id` ascending), plus accuracy, the baseline, capacity and the capacity cutoff.

| Run name | Run ID | Model | Accuracy | Baseline to beat |
| --- | --- | --- | --- | --- |
| logistic_regression | `f7fb998ad4b14abe82fa87991c088d0a` | StandardScaler + LogisticRegression(max_iter=1000) | 0.912 | 0.904 |
| decision_tree | `70c72d9321844cc0a992487a80226155` | DecisionTreeClassifier(max_depth=3, random_state=0) | 0.907 | 0.904 |

Both beat the baseline accuracy. Accuracy uses each model's default 0.5 cutoff. Logistic regression is higher by 0.005, and at capacity it also has fewer of both errors (see the next section).

## Which error costs more for this group, and the list

**Which error costs more:** A false negative or missed change will cost the group more because the group is capped by how many it can examine within every 100 returns which is 4. It is critical that returns examined are those that require a change. A missed change will cost the group more.

**2023 results, each candidate at full capacity (40 of 1,000):**

| Candidate | tn | fp | fn | tp | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | 888 | 17 | 72 | 23 | 0.575 | 0.242 |
| decision_tree | 887 | 18 | 73 | 22 | 0.550 | 0.232 |

**Candidate and threshold:** because a missed change costs more, the list uses the group's full capacity, 4 returns for every 100 scored, and the candidate is the one that catches the most changes within it (most tp, so fewest fn), with fewer fp breaking a tie. That is **logistic_regression, run `f7fb998ad4b14abe82fa87991c088d0a`**. It catches 23 changes against the tree's 22 and also has one fewer no-change exam.

**Capacity and ties:** the capacity is 40 on the 2023 holdout (1,000 returns) and 20 on the 2024 batch (500 returns). Returns are ordered by change score, highest first. When returns share the score at the cut, the group takes them in `return_id` order (ascending) until the capacity is reached, so the list never holds more than the capacity. For logistic regression, one return sits at the cutoff in each year. For the decision tree, 34 returns share its 2023 cutoff score, and 10 of its 40 flags were chosen by `return_id` alone.

**The 2024 list:** 20 of the 500 new returns, capacity cutoff score 0.390855. It is in `outputs/new_returns_list.csv` (all 500 returns in score order, `selected = 1` for the 20), and in the `selected` column of `training.to6_c4_dbbd558d0c45.features_test`.

### Checks from the submitted notebook
**Majority baseline:**

| Step | Tax years | Eligible rows (closed result) | Value |
| --- | --- | --- | --- |
| Learn the majority class | 2020 to 2022 | 2,000 | `no change` (1,808) |
| Measure its accuracy | 2020 to 2022 | 2,000 | 0.904 |

**Capacity:**

| Batch | Candidate | Batch size | Capacity | Capacity-score cutoff | Above cutoff | Equal to cutoff | Flagged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2023 holdout | logistic_regression | 1,000 | 40 | 0.375299 | 39 | 1 | 40 |
| 2023 holdout | decision_tree | 1,000 | 40 | 0.481481 | 30 | 34 | 40 |
| 2024 new returns | logistic_regression | 500 | 20 | 0.390855 | 19 | 1 | 20 |

The flagged counts agree with `outputs/holdout_predictions.csv` (40 per run, with confusion counts matching `outputs/runs.csv`) and `outputs/new_returns_list.csv` (20), as checked by the cell "Verify outcome 4 exports".

## Why a return is on the list

HN-2024-0429 has the highest score of the 500 new returns. Compared with a return with average values, its score was pushed up mostly by its low wages and adjusted gross income, its large deduction, and the amended return last year.

The model's contributions for **HN-2024-0429** (change score 0.826), in log-odds, where a positive push raises the score:

| Feature | Value | Push |
| --- | --- | --- |
| `wages_amt` | 16,100 | +1.337 |
| `agi_amt` | 19,230 | +1.272 |
| `deduction_amt` | 48,530 | +1.109 |
| `prior_year_amended` | 1 | +0.399 |

The other four features each moved it by less than 0.21. These say what moved the score, not that anything on the return is wrong. Whether to open it is the examiner's decision.

## Groups A and B

| Group | Selected / eligible closed-result 2023 returns | Selection rate | Actual changes |
| --- | --- | --- | --- |
| A | 28 / 663 | 4.22% | 65 (9.80%) |
| B | 12 / 337 | 3.56% | 30 (8.90%) |

**Gap: 0.66 percentage points** (A's rate minus B's), for the chosen candidate's final flags (logistic_regression, run `f7fb998ad4b14abe82fa87991c088d0a`).

The list takes slightly more of group A than group B. Group A also had slightly more real changes. With small gap, a few returns could have a big impact on the results.

## Two tasks: trained model or prompting

For each task: your choice, your reasons by the labelled data the group has, the cost (to build,
and to run) and the harm of a wrong answer, and who checks the output.

### The cover-sheet summary
**Choice: prompting.**
In the first scenario, it is better to prompt an LLM since it there are no labels identified in order to make a decision.

- **Labelled data:** none. The group keeps no past summaries marked good or bad, so there is nothing to train a model on, and nothing to measure one against.
- **Cost:** training would first need people to write and grade many summaries, which is slow and costly. A prompt to an existing language model needs no labelled set and can be set up quickly. Running it costs one model call per case.
- **Harm of a wrong summary:** high for each case. A summary that misstates or invents a fact can mislead the next reader of the case, and it sits in the taxpayer's file.
- **Who checks:** the examiner who worked the case reads and corrects every summary before it goes on the cover sheet. The model only drafts; the examiner's summary is the one filed.
- **Data handling:** case details are sensitive. Use only a model approved for this data inside the workspace, and send only what the summary needs.

### Letters about paying over time, sent to one of three teams
**Choice: a trained model (a text classifier).**
It is best to train a model in this instance since there is history in which labels can be created and train for each of the three teams.

- **Labelled data:** 6,000 past letters, each marked with the team that answered it, across three teams. That is enough to train a classifier and to measure its accuracy on letters held back before it routes real mail.
- **Cost:** a simple text classifier is cheap to train and very cheap to run for about 40 letters a week. It can be retrained as more answered letters are marked. A prompt would cost a model call per letter, and without using the labels its accuracy would be unmeasured.
- **Harm of a wrong route:** low and recoverable. A letter sent to the wrong team waits until that team sends it on, so the cost is a delay for the taxpayer, not a wrong decision about them.
- **Who checks:** the team that receives each letter. It spots a letter that isn't its own and sends it on. Counting forwarded letters gives the group a running error rate to compare with the held-out accuracy.
- **Data handling:** the letters come from taxpayers. Train and run the classifier inside the workspace, on this data only.

## Files and limits

**Files for this report:** `outputs/runs.csv`, `outputs/holdout_predictions.csv` (2,000 rows: 1,000 per run) and `outputs/new_returns_list.csv` (500 rows). `outputs/connection-practice.json` is a practice file and not part of this report.

**Chosen MLflow run ID:** `f7fb998ad4b14abe82fa87991c088d0a` (logistic_regression).

**Seeds and tie rule:** `DecisionTreeClassifier(random_state=0)`; logistic regression has no random step. Rows are read in `return_id` order. Ties in change score are broken by `return_id` ascending.

**Versions:** Python 3.12.3 (serverless), scikit-learn 1.7.2, pandas 2.3.3, numpy 2.3.4, shap 0.49.1, MLflow 3.12.0.

**Pinned inputs:** `training.to6_challenge4_inputs.closed_returns` version 34 (3,210 rows) and `training.to6_challenge4_inputs.new_returns` version 13 (500 rows), read with `versionAsOf` in the notebook cell "Pin input table versions".

**Steps to regenerate the three CSVs:** open `notebook.py` in Databricks on the serverless Python 3.12 environment, leave the `capacity_override` widget blank, and run all cells top to bottom. This makes two new MLflow runs and rewrites the three CSVs in `outputs/`. Match the candidates by run name.

**What could not be checked:** whether the 2024 list will catch the changes the 2023 results suggest, since no 2024 examination has closed; and what causes the group A and B gap.
