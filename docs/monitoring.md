# Monitoring

## Inputs

| Input | Created by | Used for |
|---|---|---|
| `data/production/predictions.db` | API and batch job | All three checks |
| `data/monitoring/reference.parquet` | `create_reference_data.py` | Feature drift |
| `data/monitoring/reference_predictions.parquet` | `create_reference_predictions.py` | Prediction drift |
| `GROUND_TRUTH_PATH` | You | Performance |

Each stored prediction has a UTC timestamp, product code, predicted group, probability, model version and the input features. The drift checks use all stored predictions, not a time window.

## Run

With the stack running, run the checks inside the worker container, which already has the right paths and service addresses:

```bash
docker compose exec prefect-worker python -m pipelines.monitoring_flow      # all checks
docker compose exec prefect-worker python -m monitoring.evidently_report    # feature drift
docker compose exec prefect-worker python -m pipelines.prediction_drift     # prediction drift
docker compose exec prefect-worker python -m pipelines.evaluate_performance # performance
```

To run without the containers, first set `PYTHONPATH=src:.`, use `uv run python -m ...`, and set `PUSHGATEWAY_URL=http://localhost:1604` in `.env`. Files created by the containers may not be writable by your user.

The flow retries each task twice. A task that still fails stops the flow, so later checks do not run.

## Feature drift

Evidently's `DataDriftPreset` compares the 14 features with the reference. The dataset is flagged when the share of drifted columns reaches the report's `drift_share`.

Report: `data/monitoring/reports/data_drift_<date>.html`.

## Prediction drift

The same preset compares the distribution of predicted groups. The job flags drift when the Evidently drift score for `prediction` is at least 0.1.

Report: `prediction_drift_<date>.html` in the same folder.

## Performance against labels

The job keeps the latest prediction per product code, joins it with the label file and computes macro F1.

- The label file is Parquet with `product_code` and `nova_group`, encoded **0 to 3**.
- The degradation ratio is that F1 divided by a baseline of **0.65**, set in `evaluate_performance.py`.
- A ratio below **0.85** writes a critical log. No notification is sent.
- To measure real production performance, supply labels obtained for products after they were predicted. The default file is the processed dataset.

## Metrics

| Metric | Meaning |
|---|---|
| `http_requests_total` | Requests by method, endpoint and status |
| `http_request_duration_seconds` | Request latency |
| `model_predictions_total` | Predictions by NOVA group |
| `model_prediction_duration_seconds` | Inference time per request |
| `evidently_dataset_drift` | 1 if feature drift is flagged |
| `evidently_share_of_drifted_columns` | Share of drifted features, 0 to 1 |
| `evidently_prediction_drift` | 1 if prediction drift is flagged |
| `evidently_prediction_share_drifted` | Same flag for the single prediction column |
| `model_production_macro_f1` | Macro F1 on matched predictions |
| `model_degradation_ratio` | Macro F1 divided by the baseline |

The first four come from the API, which Prometheus scrapes every 15 seconds. The rest are pushed to the Pushgateway under the jobs `batch_evidently_feature_drift`, `batch_prediction_drift` and `batch_performance_eval`. API prediction counters do not include the batch CLI.

## Grafana

Compose provisions the Prometheus data source and [`dashboard.json`](../monitoring/dashboard.json) automatically, at port 1053 or `/grafana/` through Nginx. Panels cover degradation ratio, macro F1, drift share, feature and prediction drift flags, request rate, P95 latency, 5xx rate and prediction volume.

## Reading the signals

| Observation | Check first |
|---|---|
| Latency up, traffic flat | Server memory and CPU, API logs |
| 5xx errors | API logs and the loaded model |
| Lower F1 with feature drift | Whether incoming products differ; consider retraining |
| Lower F1 without feature drift | Label quality and encoding |
| Feature drift with stable F1 | Keep watching |

These are starting points, not diagnoses. Pushed values remain until the next run, so check when the job last ran.

## Prefect

The `open-food-mlops-monitoring` flow is deployed as `production-monitoring`, every six hours (`Africa/Khartoum`), one run at a time. See [deployment](deployment.md#5-schedule-monitoring).
