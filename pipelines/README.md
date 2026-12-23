# Pipelines

Command-line and Prefect entry points that compose the core library and `serving/` helpers.

| File | Purpose |
|---|---|
| `data_ingestion_flow.py` | Download and process Open Food Facts |
| `training_flow.py` | Run an experiment (same as `main.py train`) |
| `batch_inference_flow.py` | Score a file and store predictions |
| `create_reference_data.py`, `create_reference_predictions.py` | Build the drift baseline |
| `reference_flow.py` | Ingestion plus both reference steps |
| `prediction_drift.py`, `evaluate_performance.py` | Individual monitoring checks |
| `monitoring_flow.py` | All monitoring checks |
| `deployments.py` | Register Prefect deployments; only monitoring is scheduled |

Run from the repository root with `PYTHONPATH=src:.`. Commands, inputs and outputs are in the [pipeline guide](../docs/pipeline-guide.md).
