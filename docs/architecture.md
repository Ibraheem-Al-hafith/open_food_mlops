# Architecture

## Components

| Location | Responsibility | Used by |
|---|---|---|
| `src/open_food_mlops/` | Data, features, models, evaluation, selection, tracking, settings | Everything Python except the UI |
| `serving/` | API, inference helpers, champion loading, prediction store | API, pipelines, monitoring |
| `pipelines/` | Command-line and Prefect entry points | Operators, Prefect |
| `monitoring/` | Feature drift report, prediction loading, Grafana dashboard | Pipelines, Grafana |
| `ui/` | Gradio client with its own image and dependencies | End users |
| `config/` | Experiment and logging YAML | Training, logging |
| `docker/` | Images and service configuration | Docker Compose |

## Data flow

1. Ingestion downloads the gzipped, tab-separated export, keeps rows labelled 1 to 4 and writes `data/processed/processed_data.parquet`. Labels are stored as classes 0 to 3, with `product_code` as the join key.
2. Training drops everything except the features and target, so identifiers cannot enter the model.
3. Serving maps classes back to NOVA 1 to 4 and writes features, prediction and probability to SQLite.
4. Monitoring compares stored predictions with reference data and labels.

## Model lifecycle

```mermaid
flowchart TD
    D[Processed data] --> S[Stratified sample and split]
    S --> C[Each enabled model]
    C --> T[Optional Optuna tuning]
    T --> V[Validation metrics]
    V --> F[Refit on training partition]
    F --> G{Passes all gates?}
    G -->|best macro F1| R[Register and set production alias]
    G -->|none pass| N[Registry unchanged]
```

- The splitter holds out a test partition (`test_size`). Candidates are compared on validation data taken from the training partition.
- Each candidate is logged as an MLflow run with parameters, metrics and artifacts. A candidate that raises an error is logged and skipped.
- Registration is automatic. There is no separate promotion command.
- A passing champion takes over the `production` alias. It is not compared with the previous holder of the alias.

## Features

The 14 inputs are listed in [`config/features.py`](../src/open_food_mlops/config/features.py). The transformer chain (identity, then column selection) is assembled in [`features/builder.py`](../src/open_food_mlops/features/builder.py).

## Serving

The API loads the champion once at startup. If that fails it stays up, but `/health` and prediction requests return 503. Restart it after a promotion. The offline jobs use a separate loader that falls back to the best finished run of `MLFLOW_EXPERIMENT_NAME` if the alias cannot be loaded.

Single predictions are always stored. Batch API requests are stored only with `persist: true`, and the batch CLI always stores.

## Monitoring

Operational metrics are scraped from the API. Drift and performance jobs run separately and push to the Pushgateway. See [monitoring](monitoring.md).

## Design trade-offs

| Decision | Benefit | Cost |
|---|---|---|
| One registered model holds preprocessing and estimator | Consistent transformations | A feature change requires retraining |
| Alias-based loading | Promotion without code changes | The API must restart to pick up a new version |
| SQLite prediction store | No database service to operate | Single node only |
| YAML experiments | Reviewable runs | Feature composition still lives in code |
| Separate UI image | Small image, no ML dependencies | Feature names are repeated, guarded by a contract test |
| Pushgateway for batch metrics | Works with short-lived jobs | Shows the last pushed value, which may be old |
