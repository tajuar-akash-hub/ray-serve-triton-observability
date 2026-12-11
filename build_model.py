import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", action="store_true")
args = parser.parse_args()

root = Path(__file__).resolve().parent
repository = root / ("models-gpu" if args.gpu else "models")
model_dir = repository / "lab_classifier"
version_dir = model_dir / "1"
version_dir.mkdir(parents=True, exist_ok=True)

first_weights = np.full((4, 128), 0.25, dtype=np.float32)
second_weights = np.tile([0.125, -0.125], (128, 1)).astype(np.float32)
graph = helper.make_graph(
    [
        helper.make_node("MatMul", ["features", "first_weights"], ["hidden"]),
        helper.make_node("Relu", ["hidden"], ["activated"]),
        helper.make_node("MatMul", ["activated", "second_weights"], ["scores"]),
    ],
    "lab_classifier",
    [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 4])],
    [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 2])],
    [
        numpy_helper.from_array(first_weights, "first_weights"),
        numpy_helper.from_array(second_weights, "second_weights"),
    ],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
onnx.checker.check_model(model)
onnx.save_model(model, version_dir / "model.onnx")

instance = "kind: KIND_GPU gpus: [0]" if args.gpu else "kind: KIND_CPU"
config = f'''name: "lab_classifier"
platform: "onnxruntime_onnx"
max_batch_size: 0
input [{{ name: "features" data_type: TYPE_FP32 dims: [1, 4] }}]
output [{{ name: "scores" data_type: TYPE_FP32 dims: [1, 2] }}]
instance_group [{{ count: 1 {instance} }}]
parameters {{ key: "intra_op_thread_count" value {{ string_value: "1" }} }}
parameters {{ key: "inter_op_thread_count" value {{ string_value: "1" }} }}
'''
(model_dir / "config.pbtxt").write_text(config, encoding="utf-8")
print(f"ONNX model ready in {repository.name}/lab_classifier/1")
