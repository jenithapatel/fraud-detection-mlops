# Real-Time Credit Card Fraud Detection: MLOps Pipeline

ADSP 32021 (Machine Learning Operations and Inference Engineering) final project.
Team: Jenitha Patel, Akshaj Chandwani, Sameeksha Kini, Devyani Rastogi.

An automated pipeline that trains, registers, serves and monitors a fraud
classifier on the Kaggle ULB credit card dataset (284,807 transactions, 0.17% fraud).

**Primary metric:** PR-AUC. **Operational metric:** recall at 90% precision.

## Architecture

```
creditcard.csv (DVC) → Airflow DAG [ingest → preprocess → train] → MLflow Tracking
   → Model Registry (fraud-detector@champion) → FastAPI in Docker (/predict)
   → prediction log + Prometheus metrics → Evidently drift report + Grafana / alerts
```

See `docs/architecture.md` for the diagram.

## Repository layout

| Path | What | Owner |
|---|---|---|
| `src/fraud/config.py` | Shared contract: paths, features, model name | Team |
| `src/fraud/data/` | Ingestion, validation, train/test split | Jenitha |
| `dags/` | Airflow DAG | Jenitha |
| `src/fraud/models/` | Training, metrics, MLflow registry | Akshaj |
| `src/fraud/serving/`, `docker/` | FastAPI app, Docker image | Sameeksha |
| `src/fraud/monitoring/`, `monitoring/` | Drift simulation, Evidently, Prometheus | Devyani |
| `tests/` | Unit and API tests (run in CI) | Everyone |

## Reproduce locally

Requirements: Python 3.11, Docker, and access to the team's shared Google Drive
DVC folder (or a Kaggle account as a fallback).

```bash
# 1. Install and enable the commit hook
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
git config core.hooksPath .githooks

# 2. Get the data (versioned with DVC in the team's UChicago Google Drive folder).
#    DVC's built-in Google app is blocked, so we use our own OAuth client.
#    Ask Jenitha for the client ID/secret; --local keeps them out of git.
dvc remote modify --local gdrive gdrive_client_id "<CLIENT_ID>"
dvc remote modify --local gdrive gdrive_client_secret "<CLIENT_SECRET>"
dvc pull          # first run opens a Google sign-in: use your @uchicago.edu account
# Fallback without Drive access (same file, verify the md5 matches the .dvc file):
# kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw --unzip

# 3. Split the data
python -m fraud.data.preprocess

# 4. Start MLflow, the API, Prometheus and Grafana
docker compose up -d --build

# 5. Train and register the model, then load it into the API
python -m fraud.models.train
curl -X POST localhost:8000/reload

# 6. Baseline validation with the clean test set
python -m fraud.monitoring.send_to_api data/processed/test.csv

# 7. Drift simulation, then the drift report
python -m fraud.monitoring.simulate_drift
python -m fraud.monitoring.send_to_api data/drift/amount_x10.csv
python -m fraud.monitoring.drift_report     # writes reports/drift_report.html and pushes the
                                            # drift share to the Pushgateway (--no-push to skip)
```

UIs: MLflow http://localhost:5000 · API docs http://localhost:8000/docs ·
Prometheus http://localhost:9090 (Alerts tab; `DataDriftDetected` fires after a drifted report)
· Pushgateway http://localhost:9091 · Grafana http://localhost:3000 (admin/admin; the
"Fraud Detection Monitoring" dashboard is provisioned from `monitoring/grafana/`).

## Run the pipeline with Airflow

Steps 3 and 5 above (ingest → preprocess → train → register) are orchestrated by
the DAG `fraud_training_pipeline` in `dags/`. Airflow is an opt-in compose profile
because the image is large:

```bash
dvc pull                                                # raw data must be present
docker compose --profile airflow up -d --build mlflow airflow
```

Open http://localhost:8080 (no login locally), unpause `fraud_training_pipeline`
and trigger it. Or use the CLI:

```bash
docker compose exec airflow airflow dags unpause fraud_training_pipeline
docker compose exec airflow airflow dags trigger fraud_training_pipeline
```

The repo is mounted at `/opt/airflow/project`, so the DAG reads `data/raw/` and
writes `data/processed/` on your machine. It registers the model in the `mlflow`
service. Project dependencies run in their own virtualenv inside the Airflow
image (`docker/airflow.Dockerfile`), separate from Airflow's packages. After a
run, `curl -X POST localhost:8000/reload` makes the API serve the new champion.

## Try the API

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d "{\"transactions\": [$(python -c "import pandas as p,json;print(json.dumps(p.read_csv('data/processed/test.csv').drop(columns='Class').iloc[0].to_dict()))")]}"
```

### API settings and health checks

The API reads these environment variables (set them under `api.environment` in
`docker-compose.yml`, or before `uvicorn` when running locally):

| Variable | Default | What it does |
|---|---|---|
| `FRAUD_MODEL_SOURCE` | `registry` | `registry` loads `fraud-detector@champion` from MLflow; `dummy` serves a fixed 1% model (no MLflow needed) |
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | Where the model registry lives |
| `FRAUD_LOAD_RETRIES` | `5` | Model load attempts at startup (the API can start before MLflow is ready) |
| `FRAUD_LOAD_RETRY_DELAY` | `2` | Seconds before the first retry; doubles after each failure |
| `FRAUD_LOG_LEVEL` | `INFO` | Log level for the API's request and error logs |

`GET /health` returns `{"status": "ok", "model_version": "3"}` when a model is loaded.
If loading failed, it returns `"status": "no_model"` plus an `error` field with the
reason, for example that no model has the `champion` alias yet. Train and register a
model, then `curl -X POST localhost:8000/reload`.

In the compose stack, the `mlflow` and `api` containers have healthchecks and the API
starts only once MLflow is healthy. `docker compose ps` shows `(healthy)` next to each
once it is ready; the first start takes a minute or two while MLflow installs. The API
container runs as an unprivileged user (`appuser`), not root.

Every response carries an `X-Request-ID` header (yours, if you sent one) that matches
the API's log line for that request. Requests that break the schema get a 422 whose
`error` field names the bad columns, and are counted in the Prometheus metric
`fraud_schema_violations_total`.

### Latency

Measure `/predict` latency against the running stack with `make bench` (needs a
loaded model). Measured on a laptop with the XGBoost champion:

| Batch size | p50 | p95 | p99 |
|---|---|---|---|
| 1 transaction | 2.7 ms | 3.2 ms | 3.7 ms |
| 1,000 transactions | 64.6 ms | 72.5 ms | 95.9 ms |

These are client-side round trips (HTTP + JSON + model). Screenshots and details are in
`docs/serving_evidence/`.

## Tests

```bash
ruff check . && pytest -q
```

CI (GitHub Actions) runs lint, tests and a Docker build on every PR.

## Troubleshooting

**`ModuleNotFoundError: No module named 'fraud'` from `pytest` or `uvicorn`.**
With conda installed, conda's `base` environment can stay ahead of `.venv` on your
`PATH` (your prompt shows both `(.venv) (base)`), so `pytest` and `uvicorn` run from
conda, which doesn't have the project installed. Either run `conda deactivate` before
`source .venv/bin/activate`, or call the tools through the venv's Python:
`python -m pytest -q`, `python -m uvicorn fraud.serving.app:app --reload`.

**`dvc pull` fails with `module 'lib' has no attribute 'GEN_EMAIL'`.**
The Google Drive plugin pulls in an old `pyOpenSSL` that breaks with newer
`cryptography`. Upgrade it, then pull again (pip warns about pydrive2's version pin,
but the download works):

```bash
pip install -U pyopenssl
dvc pull
```

**`curl: (56) Recv failure: Connection reset by peer` right after `docker compose up`.**
The API is still starting. With no model registered yet it retries the model load for
about 30 seconds before it starts serving. Wait until `docker compose ps` shows the
`api` container as `(healthy)`.

**`hint: The '.githooks/commit-msg' hook was ignored because it's not set as executable`.**
Run `chmod +x .githooks/commit-msg` once in your clone.

## Contributions

See `docs/contributions.md`.
