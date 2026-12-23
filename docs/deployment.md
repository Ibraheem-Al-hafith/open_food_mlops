# Deployment

How to run the Docker Compose stack on a new server. No public deployment is currently running.

## Prerequisites

- A Linux VPS with Git, Docker Engine and the Compose plugin
- Enough disk and memory for the Open Food Facts export, images and training
- A firewall in front of the server (read [Security](#security) first)

## Services

| Service | Role | Host port |
|---|---|---|
| `nginx` | Reverse proxy | 1606 |
| `fastapi` | Prediction API | 1051 |
| `ui` | Gradio UI | through Nginx only |
| `mlflow` | Tracking and registry | 1050 |
| `grafana` | Dashboards | 1053 |
| `prometheus` | Metrics | 1603 |
| `pushgateway` | Batch metrics | 1604 |
| `prefect-server` | Scheduler and UI | 1607, localhost only |
| `prefect-worker` | Runs scheduled flows | none |
| `pipeline` | Container for manual jobs; also starts a worker | none |

Nginx routes `/api/`, `/mlflow/`, `/grafana/` and `/ui/` to the matching service. Containers reach each other by service name (for example `http://mlflow:5000`); Compose sets these addresses for you.

## 1. Configure

```bash
git clone https://github.com/Ibraheem-Al-hafith/open_food_mlops.git
cd open_food_mlops
cp .env.example .env
```

In `.env`, set `APP_ENV=production`, real `UI_AUTH_USERNAME` and `UI_AUTH_PASSWORD` values and your contact in `USER_AGENT`.

In `docker-compose.yml`, set Grafana's `GF_SERVER_DOMAIN` and `GF_SERVER_ROOT_URL` from `localhost` to your server's address.

## 2. Start the training services

The API is healthy only once a model exists, and Nginx, the UI and Prometheus wait for it. Start these first:

```bash
docker compose up -d --build mlflow pushgateway prefect-server pipeline prefect-worker
```

## 3. Ingest and train

```bash
docker compose exec pipeline python pipelines/data_ingestion_flow.py
docker compose exec pipeline python main.py train --config config/experiment.yaml
```

Confirm that a champion was registered before continuing. `config/` is built into the images, so rebuild after editing it: `docker compose up -d --build pipeline prefect-worker`.

## 4. Start the full stack

```bash
docker compose up -d --build
docker compose ps
```

## 5. Schedule monitoring

```bash
docker compose exec prefect-worker python -m pipelines.deployments
docker compose exec pipeline python -m pipelines.reference_flow
```

The first command registers `production-monitoring` (every six hours) and the unscheduled `reference-generation`. The second builds the baseline. Once predictions exist, trigger a check:

```bash
docker compose exec prefect-worker prefect deployment run 'open-food-mlops-monitoring/production-monitoring'
```

Performance evaluation needs predictions that carry product codes found in the label file. See [monitoring](monitoring.md).

## 6. Verify

Replace `HOST` with `localhost` on the server or in local testing, or with the server's address.

| Check | Address |
|---|---|
| API health | `http://HOST:1606/api/health` |
| API docs | `http://HOST:1606/api/docs` |
| UI | `http://HOST:1606/ui/` |
| MLflow | `http://HOST:1606/mlflow/` or port 1050 |
| Grafana | `http://HOST:1606/grafana/` |
| Prometheus targets | `http://HOST:1603/targets` |

For Prefect, open a tunnel from your computer with `ssh -L 1607:localhost:1607 user@HOST`, then visit `http://localhost:1607`.

## Operate

```bash
docker compose logs -f fastapi          # logs
docker compose restart fastapi          # load a newly promoted model
git pull && docker compose up -d --build   # update
docker compose down                     # stop, keeping data
```

`docker compose down -v` also deletes Grafana, Prometheus and Prefect volumes.

| Data | Location |
|---|---|
| MLflow database and artifacts | `./mlflow/` |
| Datasets, predictions, reports | `./data/` |
| Grafana, Prometheus, Prefect | named volumes |

Back up `./mlflow/` and `./data/`. Pushgateway metrics are not persisted.

The API, MLflow and Prefect server have Compose health checks; the UI image defines its own.

## Troubleshooting

| Symptom | Check |
|---|---|
| `fastapi` unhealthy, dependents not starting | Train a champion (step 3), then `docker compose logs fastapi` |
| Drift task reports an empty DataFrame | Send predictions that are stored |
| "No matching valid product_code" | Predictions need product codes present in the label file |
| Scheduled runs stay pending | `docker compose logs prefect-worker` |
| Grafana redirects to localhost | Update `GF_SERVER_ROOT_URL` and recreate Grafana |

## Local Docker versus a VPS

Images that work locally give you the same code and dependencies on a server. These can still differ and are worth checking: `.env` values, the Grafana address, data and models (they are in mounted folders, not images), CPU architecture, memory, disk and firewall rules.

## Security

Before exposing the server:

- Ports 1050, 1051, 1603, 1604, 1053 and 1606 listen on all interfaces. MLflow, the API, Prometheus and Pushgateway have no authentication here. Allow only what you need, ideally through a provider firewall; Docker-published ports can bypass host rules such as `ufw`. Binding internal ports to `127.0.0.1` is another option.
- Nginx also exposes `/mlflow/` and `/api/`, so restrict port 1606 to trusted addresses or add authentication.
- Change Grafana's default admin password at first login.
- The stack has no TLS. Terminate HTTPS before real use.
- Keep `.env` out of version control.
