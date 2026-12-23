# Pipeline guide

Run the stages in order from the repository root after [development setup](development.md), with `PYTHONPATH=src:.` set and MLflow running.

## 1. Ingest and process

```bash
uv run python pipelines/data_ingestion_flow.py
```

- **Code:** `data/data_ingestor.py` in the core library.
- **Input:** `DATA_DOWNLOAD_URL`. The export is large, so allow for disk space, memory and time.
- **Output:** `data/raw/raw_data.csv.gz` and `data/processed/processed_data.parquet` (features, `nova_group` as 0 to 3, `product_code`).
- **Processing:** reads 500,000 rows at a time, keeps NOVA 1 to 4, converts features to numbers and leaves missing values empty.
- **Verify:** the log reports the saved row count.

`.success` files make reruns skip finished steps. A change to the feature schema triggers reprocessing. To download again, delete `data/raw/.success` and `data/processed/.success`.

## 2. Configure the experiment

Edit [`config/experiment.yaml`](../config/experiment.yaml). Unknown keys are rejected.

| Setting | Default configuration |
|---|---|
| `data.sample_fraction` | `0.01`, a stratified 1% sample |
| `data.test_size` | `0.2` |
| `data.validation_method` | `train_test_split`: one validation split (`n_splits` applies to the k-fold options) |
| `models` | Decision tree, random forest, logistic regression, XGBoost, LightGBM |
| `models[].tuning.enabled` | `false` for all |
| `selection` | Rank by `macro_f1`; gates: accuracy ≥ 0.50, macro F1 ≥ 0.45 |
| `tracking.experiment_name` | MLflow experiment for the runs |

CatBoost is implemented and can be added by name (`catboost`).

## 3. Train, evaluate and register

```bash
uv run python main.py train --config config/experiment.yaml
```

`uv run python pipelines/training_flow.py --config config/experiment.yaml` does the same.

For each model the orchestrator tunes (if enabled), computes accuracy, macro precision, macro recall and macro F1 on validation data, then refits on the training partition. Models passing every gate are ranked, and the best is registered as `open_food_champion` with the alias `production`. These steps are one command.

- **Output:** MLflow runs, a registered model version, local artifacts in `data/artifacts/<model>/`.
- **Verify:** the command prints `Pipeline Succeeded! Winner: <model>`, and the alias appears under Models in MLflow. If it prints that no models passed, the registry is unchanged.

## 4. Serve online

```bash
uv run python main.py serve --port 8000
curl http://localhost:8000/health
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | 200 with a loaded model, otherwise 503 |
| `POST /v1/predict` | One product |
| `POST /v1/predict/batch` | 1 to 5,000 records, validated individually |
| `GET /metrics` | Prometheus metrics |

All 14 features are required and non-negative; `fruits-vegetables-legumes_100g` is at most 100. `product_code` is optional. Unknown fields are rejected. Schemas: [`serving/schemas.py`](../serving/schemas.py).

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "product_code": "3017620422003",
    "energy_100g": 2300, "energy-kcal_100g": 550,
    "fat_100g": 30, "saturated-fat_100g": 10.6,
    "carbohydrates_100g": 57, "sugars_100g": 56, "added-sugars_100g": 5,
    "proteins_100g": 6, "fiber_100g": 0,
    "salt_100g": 0.5, "sodium_100g": 0.2,
    "fruits-vegetables-legumes_100g": 0, "water_100g": 2,
    "additives_n": 1
  }'
```

The response holds `nova_group` (1 to 4) and `probability` for that group. A batch request has the form `{"records": [ {...} ], "persist": false}` and returns `model_version`, `predictions` and per-row `errors`.

## 5. Batch inference

```bash
uv run python pipelines/batch_inference_flow.py --sample-size 10000
```

Options: `--data-path` (Parquet or CSV with all 14 feature columns; default is `GROUND_TRUTH_PATH`), `--output-path` (database), `--sample-size`. Missing values are passed to the model as missing, so the champion must support them. Predictions are appended to the database; verify with the final "Processed N records" log.

## 6. Build the monitoring reference

Requires processed data and a champion.

```bash
uv run python pipelines/create_reference_data.py
uv run python pipelines/create_reference_predictions.py
```

This writes `reference.parquet` (the features of all processed rows) and `reference_predictions.parquet` (champion predictions on up to 10,000 of them) under `data/monitoring/`. Rebuild both after changing the champion.

`uv run python -m pipelines.reference_flow` runs ingestion and both steps as one Prefect flow.

## 7. Run monitoring

Requires the reference files and stored predictions. Performance evaluation also needs predictions whose `product_code` appears in the label file.

```bash
uv run python pipelines/monitoring_flow.py
```

This runs feature drift, prediction drift and performance evaluation in that order. Verify with the HTML reports in `data/monitoring/reports/`. See [monitoring](monitoring.md).

For scheduled runs, see [deployment](deployment.md#5-schedule-monitoring). Only monitoring is scheduled; ingestion, training and batch inference are run manually.
