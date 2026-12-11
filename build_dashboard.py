import json
from pathlib import Path

datasource = {"type": "prometheus", "uid": "poridhi-prom"}
route = 'job="ray-serve",route="/predict",method="POST"'
http_requests = "ray_serve_num_http_requests_total"
total = f"sum(rate({http_requests}{{{route}}}[30s]))"
errors = f'sum(rate({http_requests}{{{route},status_code=~"5.."}}[30s]))'
p95 = (
    "histogram_quantile(0.95, sum by (le) (rate("
    f"ray_serve_http_request_latency_ms_bucket{{{route}}}[30s])))"
)
triton_success = (
    'sum(rate(nv_inference_request_success{job="triton",model="lab_classifier"}[30s]))'
)
gpu_utilization = '100 * nv_gpu_utilization{job="triton"}'


def panel(id_, title, unit, description, queries, maximum=None, threshold=None):
    defaults = {"unit": unit, "min": 0, "custom": {"spanNulls": False}}
    if maximum is not None:
        defaults["max"] = maximum
    if threshold is not None:
        defaults["thresholds"] = {
            "mode": "absolute",
            "steps": [
                {"color": "green", "value": None},
                {"color": "red", "value": threshold},
            ],
        }
        defaults["custom"]["thresholdsStyle"] = {"mode": "line"}
    return {
        "id": id_,
        "title": title,
        "type": "timeseries",
        "description": description,
        "datasource": datasource,
        "gridPos": {"x": 12 * ((id_ - 1) % 2), "y": 9 * ((id_ - 1) // 2),
                    "w": 12, "h": 9},
        "fieldConfig": {"defaults": defaults, "overrides": []},
        "targets": [
            {"refId": chr(65 + index), "expr": expression, "legendFormat": legend,
             "datasource": datasource}
            for index, (legend, expression) in enumerate(queries)
        ],
    }


dashboard = {
    "uid": "poridhi-ray-triton",
    "title": "Ray Serve + Triton Inference",
    "schemaVersion": 42,
    "refresh": "5s",
    "time": {"from": "now-15m", "to": "now"},
    "panels": [
        panel(1, "Ray HTTP p95 latency", "ms", "All POST /predict responses. SLO ≤ 100 ms.",
              [("HTTP p95", p95)], threshold=100),
        panel(2, "Request throughput", "reqps", "HTTP responses and successful Triton requests.",
              [("Ray HTTP responses", total), ("Triton successes", triton_success)]),
        panel(3, "Ray HTTP 5xx rate", "percent", "Share of HTTP responses. SLO ≤ 1%.",
              [("HTTP 5xx", f"100 * (({errors} or (0 * ({total}))) / clamp_min({total}, 1e-9))")],
              maximum=100, threshold=1),
        panel(4, "Triton GPU utilization", "percent", "Per GPU. No series is expected on CPU.",
              [("{{gpu_uuid}}", gpu_utilization)], maximum=100),
    ],
}
path = Path(__file__).resolve().parent / "grafana/dashboards/ray-triton.json"
path.write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
print(f"Dashboard ready in {path.relative_to(Path(__file__).resolve().parent)}")
