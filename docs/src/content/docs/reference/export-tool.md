---
title: "export_mlp3.py"
description: "How to use export_mlp3.py to turn PyTorch or Keras weights into an mlp3ds weight file."
---

[`tools/export_mlp3.py`](https://github.com/0xPayne/mlp3ds/blob/main/tools/export_mlp3.py) writes weights trained in Python as an mlp3ds weight file. It needs numpy, and `export` also needs PyTorch. It is a single file, so add its folder to the import path:

```python
import sys
sys.path.insert(0, "path/to/mlp3ds/tools")
from export_mlp3 import export, write_mlp3
```

## `export`

Writes the weights of a PyTorch `nn.Sequential` to a weight file, and prints the C that builds the matching network.

```python
export(model, path)
```

### Parameters

- `model`: An `nn.Sequential`. `export` reads its layers in order, including layers inside nested modules.
- `path`: The weight file to write.

### Returns

The C code as a string. `export` also prints it.

### Layers

| PyTorch layer | C call it prints | Rule |
|---|---|---|
| `nn.Linear` | `mlp_dense(g, h, out_features)` | `in_features` must equal the `out_features` of the `Linear` before it. With `bias=False`, `export` writes a bias of zeros. |
| `nn.ReLU` | `mlp_relu` | |
| `nn.LeakyReLU` | `mlp_leaky_relu` | `negative_slope` must be 0.01, PyTorch's default. |
| `nn.Sigmoid` | `mlp_sigmoid` | |
| `nn.Tanh` | `mlp_tanh` | |
| `nn.Softmax` | `mlp_softmax` | `dim` must be 1 or -1. |
| `nn.Dropout`, `nn.Identity`, `nn.Flatten` | none | Skipped. |

### Errors

| Exception | Message | Cause |
|---|---|---|
| `TypeError` | `export takes an nn.Sequential, so the layer order is the run order` | `model` is not an `nn.Sequential`. |
| `ValueError` | `layer i (...) has no mlp3ds equivalent` | A layer is not in the table above. |
| `ValueError` | `layer i (...) takes n inputs, but the layer before gives m` | A `Linear` doesn't fit the `Linear` before it. |
| `ValueError` | `layer i (...): mlp3ds's leaky ReLU has slope 0.01` | A `LeakyReLU` has another slope. |
| `ValueError` | `layer i (...): mlp3ds's softmax runs over each row, so dim must be 1 or -1` | A `Softmax` runs over another dimension. |
| `ValueError` | `the model has no Linear layer, so there are no weights to export` | The model has no weights. |

In each message, `i` counts the layers from 0, and the parentheses hold PyTorch's description of the layer.

### Caveats

- `export` checks every layer before it opens the file. If it raises an error, it writes no file.
- The printed C reads a graph named `g` and calls the input `x` and the output `out`. Its `mlp_input` takes 1 sample. Change the 1 to run more samples at once.
- A model trained with `nn.CrossEntropyLoss` ends at its last `Linear`, so the C network gives logits, not probabilities. Add `nn.Softmax(dim=1)` before you export to get probabilities. `mlp_argmax` picks the same class either way.

### Usage

#### Export a trained classifier

Build and train the model in PyTorch, then call `export`.

```python
model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
# ... train it ...
export(model, "net.mlp3")
```

`export` prints the C that builds the same network:

```c
int x = mlp_input(g, 1, 784);
int h1 = mlp_relu(g, mlp_dense(g, x, 128));
int out = mlp_dense(g, h1, 10);
```

Paste it after `mlp_new`, then load the file with [`mlp_load`](/mlp3ds/reference/saving/#mlp_load).

## `write_mlp3`

Writes a list of 2-D matrices as a weight file, for weights from any library.

```python
write_mlp3(path, params)
```

### Parameters

- `path`: The weight file to write.
- `params`: The weight matrices, in the order the C graph makes its `mlp_param` nodes. For each dense layer, that is `W` as inputs by units, then `b` as 1 by units. Each one is converted to little-endian float32.

### Returns

`None`. It prints nothing.

### Caveats

- Every matrix must be 2-D. Otherwise it raises `ValueError` with `param i has shape (...); every param must be 2-D`, before it opens the file. Reshape a bias vector to 1 by units.
- It doesn't check that the shapes fit together or match any graph. `mlp_load` checks them when the C program loads the file.
- A PyTorch `nn.Linear` stores `W` as units by inputs. Transpose it, or use `export`.
- It writes no C. Build the matching network in C yourself.

### Usage

#### Export a Keras model

For a Keras `Sequential` of `Dense` layers with biases, the default, the weights are already in this order. Every layer with weights must be such a `Dense`. Layers with no weights, such as `Dropout`, add nothing.

```python
write_mlp3("net.mlp3", [w.reshape(1, -1) if w.ndim == 1 else w
                        for layer in model.layers for w in layer.get_weights()])
```

A layer such as `keras.layers.Dense(16, activation="relu")` becomes `mlp_relu(g, mlp_dense(g, x, 16))` in C.
