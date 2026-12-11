# Ray Serve + Triton Observability

A self-contained lab that serves an ONNX model through NVIDIA Triton behind a
[Ray Serve](https://docs.ray.io/en/latest/serve/) gateway, and wires up a full
observability stack (Prometheus + Grafana) around it.

## What it does

- **Triton** hosts the `lab_classifier` ONNX model. Inside the Compose network,
  it accepts inference requests on port `8000` and exposes metrics on `8002`.
- **Ray Serve** runs an `InferenceGateway` deployment that validates requests
  with Pydantic, calls Triton over HTTP, and injects controlled failure modes
  (`normal`, `slow`, `fail`) for observability testing.
- **Prometheus** scrapes Ray Serve's metrics endpoint (`:8080`) and Triton's
  metrics endpoint (`:8002`).
- **Grafana** ships a provisioned dashboard (`Ray Serve + Triton Inference`)
  with p95 latency, throughput, 5xx rate, and GPU utilisation panels.

## How a prediction flows

1. A client sends four input numbers, called **features**, to Ray Serve as JSON
   at `POST /predict/`. Ray Serve is the **gateway**, the service that receives
   the request and checks the input.
2. Ray Serve forwards the numbers to **Triton**, the **backend** that runs the
   model. Running the model on new input is called **inference**.
3. Triton loads `model.onnx` and returns the scores. **ONNX** stands for Open
   Neural Network Exchange. The file describes the model's calculations,
   fixed weights, and input and output shapes. Triton's **ONNX Runtime**
   backend executes those calculations. This lab chose ONNX so the same
   model file can run on CPU or on an NVIDIA GPU.
4. **Prometheus** collects measurements from both services. **Grafana** queries
   Prometheus and plots the measurements on the dashboard.

With the input `[1, 2, 3, 4]`, Triton produces `[40.0, -40.0]`. In `normal`
mode, Ray returns those scores with HTTP `200`. In `fail` mode, Triton still
produces the scores and records a successful inference. Ray then deliberately
returns HTTP `503`. The two measurements let you see that the model worked
and the client still received a server error.

## The two Prometheus configuration files

Both files use YAML. The `.yml` and `.yaml` extensions follow the same syntax.
The directory and filename tell you which service uses each file.

| File | Who reads it | What it does |
| --- | --- | --- |
| `prometheus.yml` | Prometheus | Lists the Ray Serve and Triton metrics endpoints that Prometheus reads every five seconds. |
| `grafana/provisioning/datasources/prometheus.yaml` | Grafana | Registers Prometheus as the data source Grafana queries to draw the dashboard. |

Reading a metrics endpoint on a schedule is called **scraping**. Each endpoint
in the Prometheus configuration is a **scrape target**. The Prometheus
**Targets** page shows whether the latest scrape of each service succeeded.

## The Ray Serve Dockerfile, line by line

The Dockerfile builds the image that Docker Compose uses to start the Ray Serve
gateway.

| Line | What it does |
| --- | --- |
| `FROM python:3.12.12-slim-bookworm` | Starts with Python 3.12.12 on Debian Bookworm. The slim image includes fewer extra system packages. |
| `WORKDIR /app` | Sets `/app` as the working directory inside the image. The commands that follow use it as their starting directory. |
| `RUN pip install --no-cache-dir "ray[serve]==2.49.2" "protobuf==6.33.6"` | Installs Ray with the Serve dependencies and Protobuf, which encodes structured data. `==` pins the versions, and the Protobuf pin avoids a compatibility issue found during lab testing. `--no-cache-dir` keeps pip's download cache out of the image. |
| `COPY app.py serve.yaml /app/` | Copies the gateway code and its Ray Serve configuration into `/app`. `app.py` handles requests. `serve.yaml` tells Ray which app to load and which route and port to use. |

After the build, the image contains Python, the dependencies, and the two
gateway files. Compose starts the application from that image.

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

A **virtual environment** keeps the packages used by the local model generator
separate from your system Python. From this repository's directory, create and
activate it in Bash before running the setup commands:

```bash
python3 -m venv venv
source venv/bin/activate
```

If the environment already exists, run `source venv/bin/activate`. Use
`which python` to confirm that the active interpreter is under `venv/bin/`.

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
On a host with a supported NVIDIA GPU and the NVIDIA Container Toolkit, give
the Triton container access to the GPU and change its command to
`--allow-gpu-metrics=true` to collect live utilization. The default CPU setup
shows **No data** in the GPU panel. The CPU walkthrough can run on a local
Docker host or a Poridhi VM without an AWS account or credentials.

## Dashboard panels

| Panel                 | Metric                                                | SLO        |
| --------------------- | ----------------------------------------------------- | ---------- |
| Ray HTTP p95 latency | `ray_serve_http_request_latency_ms_bucket`            | ≤ 100 ms   |
| Request throughput    | `ray_serve_num_http_requests_total`, `nv_inference_request_success` | — |
| Ray HTTP 5xx rate     | `ray_serve_num_http_requests_total{status_code=~"5.."}` | ≤ 1%  |
| Triton GPU utilisation| `nv_gpu_utilization`                                   | —          |

- **p95 latency** is the time within which about 95% of requests finished.
  Ray records durations in a **histogram**, which counts requests at or
  below each time boundary. Prometheus estimates p95 from those counts.
- **Throughput** is requests per second. The panel compares HTTP responses
  from Ray with successful model calls from Triton.
- **5xx rate** is the percentage of HTTP responses with a server error. One
  `503` in every five requests gives an error rate of about 20%.
- **GPU utilisation** shows how busy each GPU is. A reported value of 0%
  is a measurement. **No data** means Prometheus has no GPU sample for that
  point in time.

An **SLI** (service level indicator) is a measurement. An **SLO** (service level
objective) is its target. The two practice targets here are p95 at or below
100 ms and 5xx at or below 1%. Grafana uses **PromQL**, the Prometheus Query
Language, to read the metrics. The request panels calculate their values
over the previous 30 seconds.

## Troubleshooting

- **502 from the gateway** — Triton is unreachable. Check `docker compose logs triton`.
- **Dashboard panels empty** — check that the two scrape targets are **UP**
  at `http://127.0.0.1:19098/targets` on the Docker host. Select a Grafana
  time range that covers your traffic run.
- **Grafana refuses to start** — `GRAFANA_ADMIN_PASSWORD` must be exported, the
  compose file fails fast without it.
