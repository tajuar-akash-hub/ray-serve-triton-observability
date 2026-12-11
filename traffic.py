import argparse
from collections import Counter
import json
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser()
parser.add_argument("phase", choices=["healthy", "degraded", "recovered"])
parser.add_argument("--seconds", type=int, default=70)
args = parser.parse_args()
if args.seconds < 1:
    parser.error("--seconds must be positive")

pattern = ["normal"]
if args.phase == "degraded":
    pattern = ["normal", "slow", "normal", "fail", "slow"]

endpoint = "http://127.0.0.1:18280/predict/"
deadline = time.monotonic() + args.seconds
counts = Counter()
index = 0
while time.monotonic() < deadline:
    started = time.monotonic()
    mode = pattern[index % len(pattern)]
    request = Request(
        endpoint,
        data=json.dumps({"features": [1, 2, 3, 4], "mode": mode}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=5) as response:
            status = response.status
            result = json.load(response)
            if result != {"scores": [40.0, -40.0]}:
                raise SystemExit(f"Unexpected prediction {result}")
    except HTTPError as error:
        with error:
            status = error.code
            if status == 503 and json.load(error) != {"detail": "Injected gateway failure"}:
                raise SystemExit("Unexpected 503 response")
    expected = 503 if mode == "fail" else 200
    if status != expected:
        raise SystemExit(f"Expected HTTP {expected} for {mode}, received {status}")
    counts[status] += 1
    index += 1
    time.sleep(max(0, 0.20 - (time.monotonic() - started)))

print(f"{args.phase}: {counts[200]} HTTP 200, {counts[503]} HTTP 503")
