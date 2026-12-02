# Data and orchestration evidence

The data stage and the training pipeline, run on Windows with Docker Desktop:
`dvc pull` → `docker compose --profile airflow up -d --build mlflow airflow` →
trigger the DAG `fraud_training_pipeline`. The raw data is the Kaggle ULB dataset
(`mlg-ulb/creditcardfraud`), versioned with DVC on the team's Google Drive remote.

## The dataset (EDA)

Generated with `python -m fraud.data.eda` from the raw data only (the held-out
test set is never read).

**Class imbalance.** 492 fraud vs 284,315 legitimate transactions (0.17%), or 1
fraud per 577. Accuracy would be about 99.8% for a model that never flags fraud,
which is why the primary metric is PR-AUC and the operational metric is recall at
90% precision.

![Class imbalance](class_balance.png)

**Amount by class.** Fraud has a lower median amount ($9.25 vs $22.00) and
clusters at $0–$1 and around $100.

![Amount by class](amount_by_class.png)

**Time of day.** The fraud rate peaks at 1.71% around hour 2, when transaction
volume is lowest. Shown as two panels, not a dual-axis chart, because the two
measures have different scales.

![Transactions and fraud rate per hour](time_patterns.png)

## Training pipeline in Airflow

The DAG runs `ingest` → `preprocess` → `train_and_register` in the opt-in
`airflow` compose service (Airflow 3.1, project dependencies in their own
virtualenv). Run `manual__2026-11-24T23:21:58` succeeded in 1 min 56 s, with
every task on its first try:

```
ingest              Loaded 284,807 rows x 31 columns; Fraud: 492 rows (0.1727%); Validation passed
preprocess          Dropped 1,081 duplicate rows; train: 226,980 rows; test: 56,746 rows
train_and_register  logreg_balanced: PR-AUC=0.8139 recall@P90=0.8289
                    Registered logreg_balanced as fraud-detector v1 @champion
```

![Airflow DAG run with all three tasks successful](airflow_dag_success.png)

## Registered model in MLflow

The DAG's last task registers the best model as `fraud-detector` and moves the
`champion` alias to it. The model version carries the `threshold` tag (decision
threshold for 90% precision) and the `semver` tag that serving reads.

This run used the scaffold's baseline logistic regression. Akshaj's XGBoost and
FLAML candidates (#6) now compete in the same task.

![fraud-detector v1 with the champion alias and threshold/semver tags](mlflow_champion.png)

## Challenges and future work

1. **Data versioning failed silently.** DVC's gitignore matcher read `data/raw/*` as
   ignoring the `data/raw` folder itself, so DVC never saw `creditcard.csv.dvc`.
   `dvc push` printed "Everything is up to date" while uploading nothing, and real git
   showed no problem. We caught it only by checking the remote with `dvc status -c`, then
   ignored file types (`data/raw/*.csv`) instead. Future work: a CI check that fails if DVC
   tracks no data, and `dvc status -c` before every release.
2. **University accounts blocked the shared data remote.** Google blocked DVC's built-in
   OAuth app for `@uchicago.edu` accounts. We created a UChicago-internal OAuth client, so
   access is limited to the university and needs no Google verification. Each teammate
   still has to get the client secret privately and set it locally. Future work: a
   service account with a Shared Drive, or a cloud bucket (GCS or S3), so CI can also
   `dvc pull` and run the pipeline on real data.
3. **Airflow runs on one machine and only on demand.** Airflow pins its own dependency
   versions, and installing MLflow, FLAML and Evidently next to them risked conflicts. We
   avoided that by giving the project its own virtualenv inside the image. `airflow standalone` uses SQLite and runs only when
   triggered by hand. Future work: a production deployment (Postgres metadata DB, Celery or
   Kubernetes executor), scheduled retraining, and triggering the DAG from Devyani's
   `DataDriftDetected` alert through an Alertmanager webhook. Also make the ingest checks a
   formal data contract (Pandera or Great Expectations) shared with the API schema.
