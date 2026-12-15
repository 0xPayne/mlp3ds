"""Exports a PyTorch model and runs build/test_export, which loads it in C and
compares its outputs with PyTorch's. Run from the repo root: make test-export."""
import subprocess
import sys

import torch
from torch import nn

sys.path.insert(0, "tools")
from export_mlp3 import export  # noqa: E402

torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(4, 16), nn.ReLU(), nn.Dropout(0.5),
    nn.Linear(16, 8), nn.Tanh(),
    nn.Linear(8, 3, bias=False), nn.Softmax(dim=1),
).eval()

code = export(model, "build/export.mlp3")
assert code == """\
int x = mlp_input(g, 1, 4);
int h1 = mlp_relu(g, mlp_dense(g, x, 16));
int h2 = mlp_tanh(g, mlp_dense(g, h1, 8));
int out = mlp_softmax(g, mlp_dense(g, h2, 3));""", code

inputs = torch.randn(5, 4)
with torch.no_grad():
    outputs = model(inputs)
inputs.numpy().astype("<f4").tofile("build/export_in.bin")
outputs.numpy().astype("<f4").tofile("build/export_out.bin")

for bad, says in [(nn.Sequential(nn.Linear(4, 4), nn.Conv1d(1, 1, 1)), "no mlp3ds equivalent"),
                  (nn.Sequential(nn.Linear(4, 4), nn.LeakyReLU(0.2)), "slope 0.01"),
                  (nn.Sequential(nn.Linear(4, 4), nn.Linear(5, 2)), "takes 5 inputs")]:
    try:
        export(bad, "build/bad.mlp3")
    except ValueError as e:
        assert says in str(e), e
    else:
        raise AssertionError(f"exported {bad}")

subprocess.run(["./build/test_export"], check=True)
