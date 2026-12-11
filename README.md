# Ray Serve + Triton Observability

A self-contained lab that serves an ONNX model through NVIDIA Triton behind a
[Ray Serve](https://docs.ray.io/en/latest/serve/) gateway, and wires up a full
observability stack (Prometheus + Grafana) around it.

## What it does

- **Triton** hosts the `lab_classifier` ONNX model and exposes the v2 HTTP API
  plus GPU/inference metrics on `:8002`.
- **Ray Serve** runs an `InferenceGateway` deployment that validates requests
  with Pydantic, calls Triton over HTTP, and injects controlled failure modes
  (`normal`, `slow`, `fail`) for observability testing.
- **Prometheus** scrapes Ray Serve's metrics endpoint (`:8080`) and Triton's
  metrics endpoint (`:8002`).
- **Grafana** ships a provisioned dashboard (`Ray Serve + Triton Inference`)
  with p95 latency, throughput, 5xx rate, and GPU utilisation panels.

## Layout

```
app.py                 Ray Serve deployment (HTTP gateway)
serve.yaml             Serve application config (route prefix /predict)
traffic.py             Load generator: healthy / degraded / recovered phases
build_model.py         Generates the ONNX model + Triton config.pbtxt
build_dashboard.py     Generates the Grafana dashboard JSON
Dockerfile             Image for the Ray Serve container
compose.yaml           Triton + Ray + Prometheus + Grafana stack
prometheus.yml         Scrape config for the two metric sources
models/                Triton model repository (lab_classifier)
grafana/               Provisioned datasources and dashboards
```

## Prerequisites

- Docker with the Compose plugin
- Python 3.12 (only needed for `build_model.py` / `build_dashboard.py`)
- An NVIDIA GPU is optional — the model runs on CPU by default

## Quick start

```bash
# 1. Generate the model (writes models/lab_classifier/1/model.onnx)
pip install numpy onnx
python build_model.py

# 2. Generate the Grafana dashboard (writes grafana/dashboards/ray-triton.json)
python build_dashboard.py

# 3. Start the stack
export GRAFANA_ADMIN_PASSWORD='change-me'
docker compose up -d

# 4. Generate traffic against the gateway
python traffic.py healthy
python traffic.py degraded
python traffic.py recovered
```

## Endpoints

| Service    | Address                          |
| ---------- | -------------------------------- |
| Gateway    | `http://127.0.0.1:18280/predict/` |
| Prometheus | `http://127.0.0.1:19098`         |
| Grafana    | `http://127.0.0.1:13008`         |

The gateway accepts `POST /predict/` with a JSON body:

```json
{ "features": [1, 2, 3, 4], "mode": "normal" }
```

`features` must contain exactly four finite floats in `[-1000, 1000]`.
`mode` controls the injected behaviour:

- `normal` — pass-through inference
- `slow` — adds a 250 ms delay
- `fail` — returns HTTP 503 after a successful upstream call

A successful response looks like:

```json
{ "scores": [40.0, -40.0] }
```

## GPU variant

To run the model on GPU, generate a GPU-flavoured model repository and point
Triton at it:

```bash
python build_model.py --gpu   # writes models-gpu/
```

Then change the Triton mount in `compose.yaml` from `./models` to `./models-gpu`.

## Dashboard panels

| Panel                 | Metric                                                | SLO        |
| --------------------- | ----------------------------------------------------- | ---------- |
| Ray HTTP p95 latency | `ray_serve_http_request_latency_ms_bucket`            | ≤ 100 ms   |
| Request throughput    | `ray_serve_num_http_requests_total`, `nv_inference_request_success` | — |
| Ray HTTP 5xx rate     | `ray_serve_num_http_requests_total{status_code=~"5.."}` | ≤ 1%  |
| Triton GPU utilisation| `nv_gpu_utilization`                                   | —          |

## Troubleshooting

- **502 from the gateway** — Triton is unreachable. Check `docker compose logs triton`.
- **Dashboard panels empty** — confirm Prometheus is up and that its targets are
  reachable at `http://prometheus:9090/targets`.
- **Grafana refuses to start** — `GRAFANA_ADMIN_PASSWORD` must be exported, the
  compose file fails fast without it.
