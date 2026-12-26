# Monitoring

| File | Purpose |
|---|---|
| `evidently_report.py` | Feature drift report and metrics |
| `predictions.py` | Loads stored predictions |
| `dashboard.json` | Grafana dashboard, provisioned by Docker Compose |

```bash
PYTHONPATH=src:. uv run python monitoring/evidently_report.py
```

Inputs, metrics and the other checks are described in the [monitoring guide](../docs/monitoring.md).
