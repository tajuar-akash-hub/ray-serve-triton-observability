import asyncio
import json
import os
from typing import Annotated, Literal
from urllib.error import URLError
from urllib.request import Request, urlopen

from pydantic import BaseModel, Field, FiniteFloat
from ray import serve
from starlette.requests import Request as IncomingRequest
from starlette.responses import JSONResponse

triton_url = os.environ["TRITON_URL"]
feature = Annotated[FiniteFloat, Field(ge=-1000, le=1000)]


class Prediction(BaseModel):
    features: list[feature] = Field(min_length=4, max_length=4)
    mode: Literal["normal", "slow", "fail"] = "normal"


def infer(features: list[float]) -> list[float]:
    payload = {
        "inputs": [
            {"name": "features", "shape": [1, 4], "datatype": "FP32", "data": features}
        ],
        "outputs": [{"name": "scores"}],
    }
    request = Request(
        f"{triton_url}/v2/models/lab_classifier/infer",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=3) as response:
        return json.load(response)["outputs"][0]["data"]


@serve.deployment(num_replicas=1, max_ongoing_requests=32)
class InferenceGateway:
    async def __call__(self, request: IncomingRequest):
        if request.url.path.rstrip("/") != "/predict":
            return JSONResponse({"detail": "Route not found"}, status_code=404)
        if request.method != "POST":
            return JSONResponse(
                {"detail": "Use POST"}, status_code=405, headers={"Allow": "POST"}
            )
        try:
            body = Prediction.model_validate(await request.json())
        except ValueError:
            return JSONResponse(
                {"detail": "Expected four finite features and a valid mode"},
                status_code=422,
            )
        if body.mode == "slow":
            await asyncio.sleep(0.25)
        try:
            scores = await asyncio.wait_for(
                asyncio.to_thread(infer, body.features), timeout=4
            )
        except (URLError, TimeoutError):
            return JSONResponse({"detail": "Triton inference unavailable"}, status_code=502)
        if body.mode == "fail":
            return JSONResponse({"detail": "Injected gateway failure"}, status_code=503)
        return JSONResponse({"scores": scores})


deployment = InferenceGateway.bind()
