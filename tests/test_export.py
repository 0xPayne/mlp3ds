"""Exports a PyTorch model and a Keras model, and after each runs
build/test_export, which loads the file in C and compares its outputs with the
model's. Run from the repo root: make test-export."""
import os
import re
import subprocess
import sys
import textwrap

import numpy as np

os.environ.setdefault("KERAS_BACKEND", "torch")
import keras  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

sys.path.insert(0, "tools")
import export_mlp3  # noqa: E402
from export_mlp3 import export, write_mlp3  # noqa: E402

# Five samples of four inputs, matching the graph in tests/test_export.c.
inputs = np.random.default_rng(0).standard_normal((5, 4)).astype("<f4")
inputs.tofile("build/export_in.bin")


def check_in_c(outputs):
    np.asarray(outputs).astype("<f4").tofile("build/export_out.bin")
    subprocess.run(["./build/test_export"], check=True)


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
with torch.no_grad():
    check_in_c(model(torch.from_numpy(inputs)))

for bad, says in [(nn.Sequential(nn.Linear(4, 4), nn.Conv1d(1, 1, 1)), "no mlp3ds equivalent"),
                  (nn.Sequential(nn.Linear(4, 4), nn.LeakyReLU(0.2)), "slope 0.01"),
                  (nn.Sequential(nn.Linear(4, 4), nn.Linear(5, 2)), "takes 5 inputs")]:
    try:
        export(bad, "build/bad.mlp3")
    except ValueError as e:
        assert says in str(e), e
    else:
        raise AssertionError(f"exported {bad}")

# Keras: run the recipe from export_mlp3's docstring as written.
keras.utils.set_random_seed(0)
model = keras.Sequential([
    keras.Input(shape=(4,)),
    keras.layers.Dense(16, activation="relu"), keras.layers.Dropout(0.5),
    keras.layers.Dense(8, activation="tanh"),
    keras.layers.Dense(3, activation="softmax"),
])
for layer in model.layers:  # Keras starts biases at zero, which would hide a lost bias
    layer.set_weights([w if w.ndim == 2 else np.random.uniform(-1, 1, w.shape)
                       for w in layer.get_weights()])
recipe = re.search(r"\n\n(    write_mlp3\(.*?\]\))\n", export_mlp3.__doc__, re.S).group(1)
exec(textwrap.dedent(recipe), {"model": model,
                               "write_mlp3": lambda _, p: write_mlp3("build/export.mlp3", p)})
check_in_c(model.predict(inputs, verbose=0))
