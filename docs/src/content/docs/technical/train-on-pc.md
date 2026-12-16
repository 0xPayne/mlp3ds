---
title: "Train on a PC"
description: "How to train a network on a PC, with mlp3ds or PyTorch or Keras, and load it on the 3DS."
---

At the end of this guide, a network you trained on a PC runs on the 3DS. The PC writes the weights to a weight file, and the 3DS program builds the same network and loads them.

## Step 1: Train the network and write a weight file

Pick the library you train with.

### With mlp3ds

On a PC, compile `src/*.c` with your program and pass `-Iinclude`. Train as you would on the console, then write the weights with `mlp_save`. [`examples/xor.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/xor.c) ends this way:

```c
mlp_save(g, "xor.mlp3");
```

Put the code that builds the network in a file with no 3DS calls, and use that file in both programs. The digit app builds its network with `digits_build` in [`digits.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-digits/digits.c). The PC trainer [`train_mnist.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-digits/train_mnist.c) and the 3DS app both call it:

```c
digits_net digits_build(mlp_graph *g, int batch)
{
    digits_net net;
    net.batch = batch;
    net.x = mlp_input(g, batch, DIGITS_PIXELS);
    net.y = mlp_input(g, batch, DIGITS_CLASSES);
    int hidden = mlp_relu(g, mlp_dense(g, net.x, DIGITS_HIDDEN));
    int logits = mlp_dense(g, hidden, DIGITS_CLASSES);
    net.probs = mlp_softmax(g, logits);
    net.loss = mlp_softmax_xent(g, logits, net.y);
    return net;
}
```

### With PyTorch

[`tools/export_mlp3.py`](https://github.com/0xPayne/mlp3ds/blob/main/tools/export_mlp3.py) writes a PyTorch `nn.Sequential` as a weight file. It needs numpy and PyTorch. Call `export` on the trained model:

```python
import sys
sys.path.insert(0, "path/to/mlp3ds/tools")
from torch import nn
from export_mlp3 import export

model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
# ... train it ...
export(model, "net.mlp3")
```

`export` writes `net.mlp3` and prints the C that builds the same network. Keep it for step 2:

```c
int x = mlp_input(g, 1, 784);
int h1 = mlp_relu(g, mlp_dense(g, x, 128));
int out = mlp_dense(g, h1, 10);
```

`export` handles these layers:

- `Linear`
- `ReLU`, and `LeakyReLU` with the default slope of 0.01
- `Sigmoid` and `Tanh`
- `Softmax` with `dim=1` or `dim=-1`

It skips `Dropout`, `Identity`, and `Flatten`. Any other layer stops it with an error that names the layer.

A model trained with `nn.CrossEntropyLoss` ends at its last `Linear`, so the C network gives scores, not probabilities. `mlp_argmax` picks the same answer either way. For probabilities, add `nn.Softmax(dim=1)` to the end of the model before you export it.

### With Keras

Pass the weights to `write_mlp3` from the same file. This call works for a Keras `Sequential` of `Dense` layers with biases, which is the Keras default:

```python
write_mlp3("net.mlp3", [w.reshape(1, -1) if w.ndim == 1 else w
                        for layer in model.layers for w in layer.get_weights()])
```

`write_mlp3` prints no C. In step 2, write one `mlp_dense` for each `Dense` layer, with the same number of units, followed by its activation.

## Step 2: Build the same network on the 3DS

**The weight file holds only the weights, so the 3DS program must build the same layers in the same order.** Paste the C that `export` printed after `mlp_new`, or call your shared build function. Change the `1` in `mlp_input` to the number of samples you want to run at once.

A program that only runs the network can leave out the label input and the loss. Neither one holds weights, so the weight file still loads.

## Step 3: Load the weights

Call `mlp_load(g, path)` after you build. It returns 0 on success and -1 on failure. It checks the shape of every weight matrix against the graph first, and a failed load leaves the graph unchanged.

Choose where the weight file lives on the 3DS:

- **Inside the program.** See [Build the weights into your program](/mlp3ds/technical/embed-weights/). The program then needs no romfs and no SD card.
- **In the app's romfs.** Call `romfsInit()` first. The digit app loads `romfs:/digits.mlp3` this way.

## Check the exporter

In a clone of mlp3ds, run `make test-export`. It exports a PyTorch model and a Keras model, loads each one in C, and checks that the C network gives the same outputs as the Python model. It needs numpy, PyTorch, and Keras.

You can now train a network on a PC and run it on the 3DS.

## Next steps

[Build the weights into your program](/mlp3ds/technical/embed-weights/) ships the weight file inside the `.3dsx`.
