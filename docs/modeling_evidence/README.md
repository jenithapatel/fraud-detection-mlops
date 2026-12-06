# Modeling and experiment tracking evidence

Real-Time Credit Card Fraud Detection MLOps Pipeline (ADSP 32021). Stage owner: Akshaj Chandwani.

# Slide 1: Metric justification

- Dataset: Kaggle ULB credit card fraud, 284,807 transactions, 0.17% fraud. After dropping 1,081 duplicate rows: 226,980 train / 56,746 test (stratified 80/20, random_state=42).

- Primary metric: PR-AUC. With 0.17% positives, accuracy and ROC-AUC look excellent even for a useless model; PR-AUC only rewards finding fraud without flooding analysts with false alarms.

- Operational metric: recall at 90% precision. It answers the business question: if at most 1 in 10 flagged transactions may be a false alarm, how much fraud do we catch?

- Model selection uses a validation split carved from train only. test.csv is never used for training or tuning; it only goes through the API for production validation.

![Figure 1. Precision-recall curve of the champion (xgboost_spw, validation). Dashed line = 90% precision target; the curve crosses it near 0.85 recall.](pr_curve_xgboost.png)

*Figure 1. Precision-recall curve of the champion (xgboost_spw, validation). Dashed line = 90% precision target; the curve crosses it near 0.85 recall.*

# Slide 2: Algorithm selection (MLflow)

Three candidates were trained and tracked in one MLflow experiment (fraud-detection). XGBoost won on both metrics.

| **Model**       | **PR-AUC** | **Recall@P90** | **Threshold@P90** |
|-----------------|------------|----------------|-------------------|
| **xgboost_spw** | 0.882      | 0.855          | 0.431             |
| flaml_automl    | 0.871      | 0.842          | 0.220             |
| logreg_balanced | 0.814      | 0.829          | 1.000             |

![PR-AUC and recall@P90 by model](model_comparison.png)

*Figure 2. Validation metrics per candidate (chart generated from the MLflow runs).*

![Figure 3. MLflow runs table: all three candidates with val_pr_auc, val_recall_at_p90 and val_threshold_at_p90.](mlflow_runs_table.png)

*Figure 3. MLflow runs table: all three candidates with val_pr_auc, val_recall_at_p90 and val_threshold_at_p90.*

![Figure 4. MLflow comparison charts (top to bottom in each chart: flaml_automl, xgboost_spw, logreg_balanced).](mlflow_comparison_chart.png)

*Figure 4. MLflow comparison charts (top to bottom in each chart: flaml_automl, xgboost_spw, logreg_balanced).*

## Candidates

- logreg_balanced: logistic regression with class_weight=balanced (baseline).

- xgboost_spw: XGBoost with scale_pos_weight (negatives per positive). Params: 300 trees, max_depth 4, learning_rate 0.1, eval_metric aucpr.

- flaml_automl: FLAML AutoML optimizing average precision, tree estimators only (xgboost, rf, extra_tree), 60 s time budget. The underlying best estimator is logged, not the AutoML object, so serving can load it.

# Slide 3: Experiment tracking and registry

- Every run logs: parameters, val_pr_auc, val_recall_at_p90, val_threshold_at_p90, and a PR-curve plot artifact.

- The best model by PR-AUC is registered as fraud-detector and given the alias champion. Serving loads fraud-detector@champion, so promoting a model needs no code change.

- Current champion: fraud-detector v1, xgboost_spw, semver 0.1.0, decision threshold 0.431 (the cutoff that achieves 90% precision on validation).

- Version tags: threshold, semver, model_type, schema_hash.

![Figure 5. Model Registry: fraud-detector v1 with the champion alias and threshold, semver, model_type and schema_hash tags.](registry_fraud_detector_v1.png)

*Figure 5. Model Registry: fraud-detector v1 with the champion alias and threshold, semver, model_type and schema_hash tags.*

![Figure 6. Winning run (xgboost_spw): metrics, parameters, source branch and commit, and the registered model it produced.](mlflow_winning_run_detail.png)

*Figure 6. Winning run (xgboost_spw): metrics, parameters, source branch and commit, and the registered model it produced.*

![Figure 7. Logged models: only the winning run (xgboost_spw) is registered as fraud-detector v1.](mlflow_models_list.png)

*Figure 7. Logged models: only the winning run (xgboost_spw) is registered as fraud-detector v1.*

## Semantic versioning rule

| **Bump** | **When**                                     | **Example** |
|----------|----------------------------------------------|-------------|
| MAJOR    | Feature schema changes (schema_hash differs) | 1.0.0       |
| MINOR    | New algorithm becomes champion               | 0.2.0       |
| PATCH    | Retrain of the same algorithm                | 0.1.1       |

## Class imbalance: class weights vs SMOTE

Each learner was trained with class weighting and with SMOTE (synthetic oversampling inside the training fold only), on the same train/validation split. Separate MLflow experiment (fraud-detection-imbalance); nothing registered.

| **Learner** | **Strategy** | **PR-AUC** | **Recall@P90** |
|-------------|--------------|------------|----------------|
| xgboost     | class weight | 0.882      | 0.855          |
| xgboost     | SMOTE        | 0.872      | 0.842          |
| logreg      | class weight | 0.814      | 0.829          |
| logreg      | SMOTE        | 0.814      | 0.842          |

- Class weighting is as good or better. For XGBoost it wins on both metrics (PR-AUC 0.882 vs 0.872).

- For logistic regression PR-AUC is identical. SMOTE's recall@P90 is higher by 0.013, which is one extra fraud case (the validation split has about 76 frauds), so it is not meaningful evidence.

- Class weights are also simpler: no synthetic rows, no imbalanced-learn dependency in the serving image. We keep scale_pos_weight / class weights for the champion.

- Caveat: a single split, so differences of about 1 point are within noise.

![Figure 8. MLflow experiment fraud-detection-imbalance: the four class-weight / SMOTE runs.](mlflow_imbalance_runs.png)

*Figure 8. MLflow experiment fraud-detection-imbalance: the four class-weight / SMOTE runs.*

# Slide 4: Challenges and future work

- Challenge: extreme imbalance. Handled with scale_pos_weight and class weights; accuracy was never used for selection.

- Challenge: logreg_balanced's 90%-precision threshold lands at 1.00 because class-weighted probabilities are poorly calibrated, so its threshold is not usable as is.

- Challenge: tooling friction. MLflow 3's default skops format rejects XGBoost types (we log with cloudpickle), and FLAML's AutoML object is not loadable by serving.

- Future work: probability calibration, repeated cross-validation to confirm the SMOTE vs class-weight result, automated champion promotion gated on PR-AUC, and retraining triggered by the drift alert.

# Slide 5: My engineering contribution

- Candidate models: XGBoost and FLAML AutoML added to the training pipeline.

- Experiment tracking: per-run params, PR-AUC, recall@P90, threshold and PR-curve artifacts.

- Registry: champion alias, threshold tag, and automated semantic versioning with model_type and schema_hash tags.

- Class-imbalance study (class weights vs SMOTE) run on the real data; finding: class weights match or beat SMOTE. Unit tests included. PRs \#6, \#7 and \#8 merged.

# Screenshots checklist

- Done: PR-curve artifact, runs table, comparison chart, models list, Model Registry page.

- Done: winning run detail page and the fraud-detection-imbalance experiment runs.
