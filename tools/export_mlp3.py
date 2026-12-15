"""Write PyTorch models, or any list of weight matrices, as mlp3ds weight files.

    from export_mlp3 import export
    export(model, "net.mlp3")   # prints the C that builds the matching graph

export() takes an nn.Sequential of Linear, ReLU, LeakyReLU(0.01), Sigmoid,
Tanh and Softmax(dim=1 or -1) layers. Dropout, Identity and Flatten are
skipped. A model trained with CrossEntropyLoss ends at its last Linear, so the
C graph gives logits: add nn.Softmax(dim=1) before exporting for
probabilities. mlp_argmax picks the same class either way.

For other libraries, call write_mlp3() with the params in mlp3ds order: for
each dense layer, W as inputs x units, then b as 1 x units. A Keras
Sequential of Dense layers with biases (the default) is already in that
layout; every layer with weights must be such a Dense.
Build the matching graph in C by hand:

    write_mlp3("net.mlp3", [w.reshape(1, -1) if w.ndim == 1 else w
                            for layer in model.layers for w in layer.get_weights()])
"""
import struct

import numpy as np

VERSION = 1


def write_mlp3(path, params):
    """Write 2-D float matrices in the order the C graph builds its params.

    For PyTorch use export(): a Linear stores W as units x inputs.
    """
    mats = [np.asarray(p, dtype="<f4") for p in params]
    for i, m in enumerate(mats):
        if m.ndim != 2:
            raise ValueError(f"param {i} has shape {m.shape}; every param must be 2-D")
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"MLP3", VERSION, len(mats)))
        for m in mats:
            f.write(struct.pack("<II", *m.shape))
            f.write(np.ascontiguousarray(m).tobytes())


def export(model, path):
    """Write an nn.Sequential's weights to path; print and return the matching C."""
    from torch import nn

    if not isinstance(model, nn.Sequential):
        raise TypeError("export takes an nn.Sequential, so the layer order is the run order")

    activations = {nn.ReLU: "mlp_relu", nn.LeakyReLU: "mlp_leaky_relu",
                   nn.Sigmoid: "mlp_sigmoid", nn.Tanh: "mlp_tanh", nn.Softmax: "mlp_softmax"}
    skipped = (nn.Dropout, nn.Identity, nn.Flatten)

    params, lines = [], []
    inputs = width = None
    cur, expr = "x", None
    layers = [m for m in model.modules() if not list(m.children())]
    for i, layer in enumerate(layers):
        where = f"layer {i} ({layer})"
        if isinstance(layer, nn.Linear):
            if width is not None and layer.in_features != width:
                raise ValueError(f"{where} takes {layer.in_features} inputs, but the layer before gives {width}")
            if expr is not None:
                cur = f"h{len(lines) + 1}"
                lines.append(f"int {cur} = {expr};")
            inputs = layer.in_features if inputs is None else inputs
            width = layer.out_features
            w = layer.weight.detach().cpu().float().numpy()
            b = (layer.bias.detach().cpu().float().numpy() if layer.bias is not None
                 else np.zeros(width, dtype=np.float32))
            params += [w.T, b.reshape(1, -1)]
            expr = f"mlp_dense(g, {cur}, {width})"
        elif type(layer) in activations:
            if isinstance(layer, nn.LeakyReLU) and layer.negative_slope != 0.01:
                raise ValueError(f"{where}: mlp3ds's leaky ReLU has slope 0.01")
            if isinstance(layer, nn.Softmax) and layer.dim not in (1, -1):
                raise ValueError(f"{where}: mlp3ds's softmax runs over each row, so dim must be 1 or -1")
            expr = f"{activations[type(layer)]}(g, {expr or cur})"
        elif not isinstance(layer, skipped):
            raise ValueError(f"{where} has no mlp3ds equivalent")

    if inputs is None:
        raise ValueError("the model has no Linear layer, so there are no weights to export")
    write_mlp3(path, params)
    code = "\n".join([f"int x = mlp_input(g, 1, {inputs});", *lines, f"int out = {expr};"])
    print(code)
    return code
