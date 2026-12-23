# 🧪 Tests

> Unit and integration test suites.

## 🎯 Purpose

Guard the contracts of every module. Unit tests are fast and isolated; integration tests exercise the full orchestrator on a synthetic dataset.

## 🧩 Structure

- `unit/`: models, configuration, data handling, tuning, tracking and monitoring helpers
- `serving/`: API, inference, prediction store and batch inference
- `integration/`: orchestrator run on synthetic data
- `test_ui_feature_contract.py`: keeps UI and model feature names aligned

## 🧪 Running

From the repository root:

```bash
PYTHONPATH=src:ui:. uv run pytest tests -q
```

The UI's own tests are in [`ui/`](../ui/README.md). See [development](../docs/development.md#tests).

## 🔌 Contract

- **Unit tests must not touch the network or the filesystem** beyond `tmp_path`.
- **Model tests are parametrized** — add a new model to the parametrize list, don't write a new test function.
- **Optional deps guarded** — `@pytest.mark.skipif(xgb is None, ...)` for xgboost/lightgbm/optuna.
- **Registry tests use a fixture** that backs up and restores `_MODEL_REGISTRY`.

## ➕ Adding Tests

- **New model** → append to the `parametrize` list in `test_model_implementation.py`
- **New transformer** → assert column stability across `fit_transform` / `transform`
- **New endpoint** → use FastAPI's `TestClient`
- **New pipeline** → add an integration test under `tests/integration/`

## ⚙️ Design Decisions

- **Synthetic data via `make_classification`** — no fixture files, fast, deterministic.
- **`conftest.py` centralizes fixtures** — no duplication across test files.
- **`tmp_path` for I/O** — pytest auto-cleans it.

## 🚧 What Does NOT Belong Here

- Notebooks → `notebooks/`
- Fixture files > 1 MB (generate synthetic data instead)
- Real datasets

## 🔗 Related

- [Models subsystem](../src/open_food_mlops/models/README.md)
- [Orchestrator](../src/open_food_mlops/experiments/orchestrator.py)
