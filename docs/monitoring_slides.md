# Monitoring and drift engineering: slide content (Devyani)

Written for: the course presentation, where each member gets about 2 of the 10 minutes. Paste
these into the team deck. Every number comes from `docs/monitoring_baseline.md` and
`docs/drift_evidence/`; screenshots are in `docs/drift_evidence/`.

## Slide 1: What we monitor and why (about 40 s)

**Title:** Monitoring: catching a model that silently degrades

- Fraud models fail quietly: labels arrive late, so accuracy can't be watched live.
  We watch the inputs and the API instead.
- Three signals, three alerts:

| Signal | Tool | Alert |
|---|---|---|
| Input drift (share of drifted columns, Evidently) | Pushgateway, Prometheus | `DataDriftDetected` > 3% |
| Schema changes (dropped or renamed column, rejected with 422) | API counter, Prometheus | `SchemaViolationsDetected` > 0 |
| Output and service health (fraud rate, p95 latency, model loaded) | API metrics, Prometheus | `FraudRateSpike`, `HighPredictLatency`, `NoModelLoaded` |

- Diagram: `predictions.csv` (every prediction) → Evidently report → Pushgateway →
  Prometheus → alerts and a Grafana dashboard.
- Thresholds are not guesses: they come from a clean baseline (next slide).

**Say:** "We can't wait for fraud labels, so we monitor what we can see immediately."

## Slide 2: Baseline, then break it on purpose (about 50 s)

**Baseline (clean test set through the API):**

| Metric | Value |
|---|---|
| PR-AUC against labels | 0.825 (0.882 at training time; the test set has only about 95 frauds) |
| Predicted fraud rate | 0.153% (actual 0.167%) |
| Precision / recall at the registered threshold | 0.874 / 0.800 |
| Evidently drift share | 0% |
| Server-side p95 latency | about 10 ms |

**Alert thresholds derived from it:** `FraudRateSpike` 2% to 0.5%, `HighPredictLatency`
500 ms to 100 ms.

**Drift scenarios, built from the clean test set:**

| Scenario | Drifted columns | Fraud rate |
|---|---|---|
| Clean | 0% | 0.16% |
| Amount x 10 | 3% (1 of 30) | 0.20% |
| V1 and V2 swapped | 7% | 0.16% |
| Out-of-range V features | **93%** | 0.40% |
| Dropped or renamed column | n/a: every request rejected with 422 | n/a |

**Say:** "We corrupted the clean data five ways and checked the monitoring noticed each one."

## Slide 3: Evidence it works (about 30 s)

Use side by side, from `docs/drift_evidence/`:
- Before: `grafana_clean_top.png` (drift tile 0.0%) and `prometheus_alert_resolved.png`.
- After: `grafana_after_top.png` (drift tile 93.3%) and `prometheus_alert_firing.png`.
- Backup slide: `evidently_out_of_range.png` (28 of 30 columns drifted) and the schema
  screenshots `schema_alert_firing.png`, `schema_dashboard.png`.

**Say:** "Same pipeline, same dashboard: clean traffic is green, corrupted traffic fires the alert within a minute."

## Slide 4: My engineering contribution and what we learned (about 30 s)

**My contribution (PRs #11 to #16 and #21):**
- Baseline validation and data-driven alert thresholds.
- Five drift and schema scenarios; the sender now reports 422s instead of crashing.
- Pushgateway, drift-share metric and alert; Grafana dashboard provisioned from JSON.
- Found and fixed a real bug: a new Prometheus counter's first burst is invisible to
  `increase()`, so the 422 counter is now created at 0 on startup.

**Challenges and future work (the 2 to 3 bullets for rubric item g):**
1. **Output monitoring misses input drift.** Even the worst scenario only moved the predicted
   fraud rate from 0.16% to 0.40%, under the 0.5% alert, so the drift share is the primary
   alert. Future work: monitor the probability distribution and add performance monitoring
   once delayed labels arrive.
2. **Thresholds are fragile at small scale.** `amount_x10` crossed the 3% limit by a single
   column, and the baseline rests on about 95 frauds. Future work: rolling-window thresholds
   and per-feature severity.
3. **No automatic response yet.** The drift alert only notifies; it does not retrain. Future
   work: trigger the Airflow training DAG from the alert (needs an Alertmanager webhook).
   Also scope the latency alert by batch size: a 1,000-row batch has p99 close to 100 ms.

## Questions to expect, with answers

- **Why not alert on the fraud rate alone?** The numbers above: it barely moves under input
  drift. It is still kept as a second, cheaper signal.
- **Why 3%?** The clean baseline is 0%, so any drifted column is a signal. The cost is
  sensitivity to a single column (`amount_x10`).
- **Why didn't you lower `FraudRateSpike`?** At 0.5% it never fires in our scenarios, but
  lowering it toward the 0.15% baseline would false-alarm on small batches with so few frauds.
  We chose to keep it as a coarse backstop and rely on drift share.
- **Why does the schema alert use a counter, not Evidently?** Rejected requests never reach the
  model or the prediction log, so Evidently cannot see them.
- **Did you build the retrain trigger?** No; it is listed as future work. The pieces exist
  (the alert and the DAG), but the webhook between them is not built.
