# Open Food MLOps

An MLOps platform that trains, serves and monitors models predicting the NOVA food-processing group of Open Food Facts products.

It covers the path from the raw data export to a registered model behind a REST API and web UI, with scheduled drift and performance monitoring.

## Problem and motivation

[NOVA](https://world.openfoodfacts.org/nova) sorts food into four groups by degree of processing, from unprocessed or minimally processed (1) to ultra-processed (4).

Open Food Facts holds more than 7 million product records, but only about 1.1 million have a NOVA group. The database derives NOVA from ingredient and category information, and reviewing products with incomplete information takes human effort. A model working from nutritional values could offer a first estimate for unlabelled or newly registered products and support expert review. It is not a replacement for that review, and no reduction in workload has been measured.

Research such as [Arora et al., *Application of machine learning to predict food processing level using Open Food Facts*](https://arxiv.org/abs/2512.17169) studies this task on over 900,000 products. My goal is the engineering around such work: reproducible experiments, model selection, serving and monitoring, so that better approaches can be deployed without rebuilding the infrastructure. The paper's methods are not yet implemented here.

## Capabilities

| Area | What the platform does |
|---|---|
| Data | Downloads the Open Food Facts export and processes it in chunks into Parquet |
| Experiments | Runs the models declared in YAML, with optional Optuna tuning |
| Selection | Applies minimum quality gates, ranks by macro F1 and registers the champion in MLflow |
| Serving | FastAPI single and batch prediction, a Gradio UI and a batch CLI |
| Monitoring | Stores predictions, measures feature and prediction drift with Evidently, evaluates against labels |
| Operations | Prometheus, Grafana, a Prefect schedule, Docker Compose, Nginx and GitHub Actions |

## Project Demo

[![Open Food MLOps Demo](https://img.youtube.com/vi/p0lYkKFoIi0/maxresdefault.jpg)](https://www.youtube.com/watch?v=p0lYkKFoIi0)

*Click the thumbnail to watch the project demonstration.*

## Architecture

```mermaid
flowchart LR
    OFF[Open Food Facts] --> ING[Ingestion and processing]
    ING --> FEAT[Feature pipeline]
    FEAT --> EXP[Experiment orchestrator]
    EXP --> SEL{Quality gates and ranking}
    SEL --> REG[(MLflow tracking and registry)]
    REG -->|production alias| API[FastAPI]
    REG --> BATCH[Batch inference]
    UI[Gradio UI] --> API
    API --> DB[(SQLite predictions)]
    BATCH --> DB
    PREF[Prefect] --> MON[Drift and performance jobs]
    DB --> MON
    MON --> PG[Pushgateway] --> PROM[Prometheus] --> GRAF[Grafana]
    API --> PROM
```

Processed data feeds an experiment that trains each candidate and registers the best one that passes the gates. The API and batch job load that model by alias and record predictions, which the monitoring jobs compare with a reference baseline.

## Engineering decisions

- **Experiments are configuration.** Models, parameters, gates and sampling live in [`config/experiment.yaml`](config/experiment.yaml), validated by Pydantic, so a run is reviewable and repeatable.
- **Preprocessing ships with the model.** The fitted feature pipeline and estimator are registered as one MLflow model, so serving applies the same transformations as training.
- **Consumers follow an alias.** They load `open_food_champion@production`, so promoting a model needs no code change.
- **One inference path.** The API and batch jobs share label mapping and probability validation.
- **ML logic is separate from delivery.** The core library, serving, pipelines and UI are distinct; the UI talks to the API over HTTP only.
- **Batch jobs push metrics.** Short-lived monitoring jobs use a Pushgateway because Prometheus cannot scrape a finished process.

## Project status

| Level | Status |
|---|---|
| Implemented | Everything under Capabilities |
| Tested automatically | Unit, serving and orchestrator tests run in GitHub Actions; UI tests run separately |
| Run locally | Docker images |
| Previously deployed | An earlier version ran end to end on a VPS |
| Live deployment | None; the VPS subscription has expired |

The deployment used a simple baseline with limited features, to validate the pipeline and infrastructure. **No model benchmark is claimed.** The thresholds in the experiment file are promotion gates, not results, and the default configuration trains on a 1% sample.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). This runs the test suite without downloading data:

```bash
git clone https://github.com/Ibraheem-Al-hafith/open_food_mlops.git
cd open_food_mlops
uv sync --frozen
PYTHONPATH=src:ui:. uv run pytest tests -q
```

To train and serve a model, follow the [pipeline guide](docs/pipeline-guide.md).

## Documentation

- [Architecture](docs/architecture.md)
- [Development setup](docs/development.md)
- [Pipeline guide](docs/pipeline-guide.md)
- [Monitoring](docs/monitoring.md)
- [Deployment](docs/deployment.md)

## Limitations and roadmap

- The model uses 13 nutritional values and the additive count, with no ingredient text or categories.
- Predictions need all 14 inputs through the API.
- SQLite storage limits the platform to a single node.
- The API has no authentication.
- Predictions are not dietary or medical advice.

Planned next: research-informed features and models, explanations (SHAP or similar) shown with each prediction for expert review, then redeployment and evaluation.

## License and contact

[MIT](LICENSE). Maintained by Ibrahim Alhafiz ([ibraheem.d.alhafiz@gmail.com](mailto:ibraheem.d.alhafiz@gmail.com)).
