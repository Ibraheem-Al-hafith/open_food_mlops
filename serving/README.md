# Serving

FastAPI inference, champion loading and prediction storage.

| File | Purpose |
|---|---|
| `app.py` | Routes; loads the champion at startup |
| `schemas.py` | Request and response contracts |
| `inference.py` | Label mapping (0–3 to NOVA 1–4) and probabilities |
| `model_loader.py` | Model loading for offline jobs, with best-run fallback |
| `metrics.py` | Request metrics and `/metrics` |
| `prediction_store.py` | SQLite persistence |

Endpoints: `GET /health`, `POST /v1/predict`, `POST /v1/predict/batch`, `GET /metrics`. Single predictions are stored in a background task; batch requests are stored only with `persist: true`.

See the [request examples](../docs/pipeline-guide.md#4-serve-online) and [architecture](../docs/architecture.md#serving).
