# Docker

Images and service configuration used by [`docker-compose.yml`](../docker-compose.yml).

| Path | Purpose |
|---|---|
| `Dockerfile.fastapi` | Prediction API |
| `Dockerfile.mlflow` | MLflow server |
| `Dockerfile.pipeline` | Pipeline jobs and Prefect worker |
| `Dockerfile.ui` | Gradio UI |
| `nginx.conf` | Routes `/api/`, `/mlflow/`, `/grafana/`, `/ui/` |
| `prometheus.yml` | Scrapes the API and Pushgateway |
| `grafana/provisioning/` | Data source and dashboard provisioning |

Ports, startup order, volumes and security are covered in [deployment](../docs/deployment.md).
