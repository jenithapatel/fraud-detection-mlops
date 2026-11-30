# Serving evidence

The full stack run on a laptop (MacBook Air, Docker Desktop) by following only the
README: `docker compose up -d --build` → `python -m fraud.models.train` →
`POST /reload` → `/predict`. The model is `fraud-detector@champion` version 1
(XGBoost), served by the API container.

## Cold start: containers come up in the right order

`mlflow` and `api` both report `(healthy)`. Before any model is trained, `/health`
answers with the reason there is no model instead of failing:

```
{"status":"no_model","model_version":null,"error":"RestException: RESOURCE_DOES_NOT_EXIST: Registered Model with name=fraud-detector not found"}
```

![docker compose ps with healthy containers](healthchecks.png)

## Loading the trained model

After training, `POST /reload` switches the API to the new champion. On later
restarts the API finds the champion by itself at startup (no `/reload` needed).

```
{"status":"ok","model_version":"1"}
```

![POST /reload](reload.png)

## Live predictions

One real fraud row and one legitimate row from `test.csv` (sent through the API,
which is the only allowed use of the test set):

| Row | `fraud_probability` | `is_fraud` |
|---|---|---|
| Fraud (`Class = 1`) | 0.9991 | true |
| Legitimate (`Class = 0`) | 0.0000013 | false |

The decision threshold in the response (0.431) comes from the model's `threshold`
tag in the registry (the cut-off for 90% precision), not from the API.

![live /predict call](predict.png)

The interactive API docs at `http://localhost:8000/docs`:

![API docs](api_docs.png)

## Latency

`make bench` (`python -m fraud.serving.benchmark`): 100 timed requests per batch
size after 5 warm-up requests, rows sampled from `train.csv`.

| Batch size | p50 | p95 | p99 |
|---|---|---|---|
| 1 transaction | 2.7 ms | 3.2 ms | 3.7 ms |
| 1,000 transactions | 64.6 ms | 72.5 ms | 95.9 ms |

These are client-side round trips: HTTP, JSON encoding of 30 features per row,
validation, the model and the prediction log write. The ~10 ms p95 in
`docs/monitoring_baseline.md` is the server-side model time only (the
`fraud_predict_latency_seconds` histogram), so most of a large batch's time is
spent moving and validating JSON, not in XGBoost.

A single transaction scores in about 3 ms, so real-time scoring before settlement
is comfortably within budget. A 1,000-row batch at p95 72.5 ms is under the
`HighPredictLatency` alert (100 ms), but its p99 (95.9 ms) is close, so very large
batches should be split or the alert should be scoped to single-row traffic.

## What the API adds to monitoring

- `fraud_schema_violations_total{path}` counts every 422. The schema-change drift
  scenarios (dropped or renamed column) never reach the model, so Evidently can't
  see them, but they show up in this Prometheus counter.
- Every response carries an `X-Request-ID` that matches the API's log line, so a
  failing call can be traced to the server log.
