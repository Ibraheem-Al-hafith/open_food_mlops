# Development

## Prerequisites

- Git, Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Docker with Compose, for the services

## Setup

```bash
git clone https://github.com/Ibraheem-Al-hafith/open_food_mlops.git
cd open_food_mlops
uv sync --frozen
cp .env.example .env
export PYTHONPATH=src:.
```

The project is not installed as a package, so `PYTHONPATH` is required. In PowerShell use `$env:PYTHONPATH="src;."`. Run all commands from the repository root.

## Environment variables

Settings are read from the environment and `.env` by [`settings.py`](../src/open_food_mlops/config/settings.py).

| Variable | Purpose | Value in `.env.example` |
|---|---|---|
| `APP_ENV` | `production` rejects localhost MLflow and Pushgateway URLs | `development` |
| `MLFLOW_TRACKING_URI` | MLflow server | `http://localhost:1050` |
| `MLFLOW_EXPERIMENT_NAME` | Default experiment, and fallback for offline model loading | `open-food-mlops-v2` |
| `PUSHGATEWAY_URL` | Batch metrics target | `http://localhost:1604` |
| `DATA_DOWNLOAD_URL`, `USER_AGENT` | Data download; put your contact in the user agent | Open Food Facts export |
| `PREDICTIONS_PATH` | Prediction database | `data/production/predictions.db` |
| `GROUND_TRUTH_PATH` | Labels for evaluation; also default input for reference and batch jobs | processed dataset |
| `REFERENCE_DATA_PATH`, `REFERENCE_PREDICTIONS_PATH`, `REPORTS_DIR` | Monitoring files | under `data/monitoring/` |
| `UI_AUTH_USERNAME`, `UI_AUTH_PASSWORD` | UI login under Compose | placeholders, change them |

## Configuration files

- [`config/experiment.yaml`](../config/experiment.yaml): data sampling, models, tuning, gates, MLflow experiment
- [`config/logging.yaml`](../config/logging.yaml): console and daily-rotated file logs in `logs/`

## Local services

```bash
docker compose up -d --build mlflow       # http://localhost:1050
docker compose up -d pushgateway          # http://localhost:1604, optional
```

Without a Pushgateway, monitoring jobs log a warning and still write reports.

## Run components

After [training a model](pipeline-guide.md):

```bash
uv run python main.py serve --port 8000   # API docs at http://localhost:8000/docs
```

In another terminal, for the UI:

```bash
cd ui
UI_API_URL=http://localhost:8000 uv run --with-requirements requirements.txt python -m food_ui.app
```

The UI listens on http://localhost:7860. Its settings are in the [UI README](../ui/README.md).

## Tests

```bash
PYTHONPATH=src:ui:. uv run pytest tests -q    # same command as CI
cd ui && uv run --with-requirements requirements.txt --with pytest pytest -q
```

CI ([workflow](../.github/workflows/ci.yml)) runs the first command on every push and pull request.

## Extending

- [Add a model](../src/open_food_mlops/models/ADDING_A_MODEL.md)
- [Add a feature transformer](../src/open_food_mlops/features/ADDING_A_TRANSFORMER.md)
- Adding an input feature also means updating `config/features.py`, the column list in `features/builder.py`, `serving/schemas.py` and `ui/food_ui/features.py`, then reprocessing and retraining.

## Common issues

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError: open_food_mlops` | Set `PYTHONPATH` |
| `/health` returns 503 | No champion could be loaded; check MLflow, train, restart the API |
| "No models passed quality gates" | No candidate reached the thresholds; check the MLflow runs |
| "MLflow experiment ... does not exist" in an offline job | No champion alias and no matching fallback experiment; train first |
| Connection refused on port 1050 | Start MLflow |
