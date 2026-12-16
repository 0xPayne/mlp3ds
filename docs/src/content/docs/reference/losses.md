---
title: "Losses"
description: "The loss functions a graph can train against."
---

A loss is one number that says how far the network's outputs are from the right answers. Training changes the weights to make it smaller. Each function here adds a 1x1 loss node. Pass its id to [`mlp_forward`](/mlp3ds/reference/running/#mlp_forward) and [`mlp_backward`](/mlp3ds/reference/training/#mlp_backward).

## `mlp_softmax_xent`

Adds a loss for picking a class, the mean cross-entropy of `softmax(logits)` against the labels.

```c
int mlp_softmax_xent(mlp_graph *g, int logits, int labels);
```

### Parameters

- `g`: The graph to add the loss to.
- `logits`: The raw scores, one row per sample and one column per class. It is usually the last `mlp_dense`.
- `labels`: The right answers, the same shape as `logits`, usually an input. Each row is one-hot: 1 in the column of the right class and 0 elsewhere. Any row of probabilities that sums to 1 also works.

### Returns

The id of a 1x1 node, or -1 if the graph has failed. After `mlp_forward`, `mlp_data(g, loss)[0]` holds the loss averaged over the samples.

### Caveats

- `logits` and `labels` must be nodes in this graph. Otherwise the graph fails with `"invalid node id"`.
- `labels` must be built with the same rows and columns as `logits`. Otherwise the graph fails with `"softmax_xent: logits and labels differ in shape"`.
- Pass the logits, not an `mlp_softmax` node. The loss applies softmax itself, so a softmax node gets softmax twice and the loss measures the wrong thing.
- The average covers the rows in use. After `mlp_set_batch(g, n)`, only the first `n` samples count.

### Usage

#### Train a network that picks one of 3 classes

Build the labels as an input with one row per sample and one column per class.

```c
int x = mlp_input(g, 16, 60);
int y = mlp_input(g, 16, 3);
int logits = mlp_dense(g, mlp_relu(g, mlp_dense(g, x, 32)), 3);
int loss = mlp_softmax_xent(g, logits, y);
```

#### Write one-hot labels

Zero the labels, then put a 1 in the column of each sample's class.

```c
float *labels = mlp_data(g, y);
memset(labels, 0, 16 * 3 * sizeof(float));
for (int i = 0; i < 16; i++)
    labels[i * 3 + classes[i]] = 1.0f;
```

## `mlp_mse`

Adds a loss for predicting numbers, the mean squared error of `pred` against `target`.

```c
int mlp_mse(mlp_graph *g, int pred, int target);
```

### Parameters

- `g`: The graph to add the loss to.
- `pred`: The network's output, usually an `mlp_dense` with no activation after it.
- `target`: The numbers each sample should give, the same shape as `pred`, usually an input.

### Returns

The id of a 1x1 node, or -1 if the graph has failed. After `mlp_forward`, `mlp_data(g, loss)[0]` holds the mean of `(pred - target)^2` over every number in the rows in use. This matches PyTorch's `nn.MSELoss`.

### Caveats

- `pred` and `target` must be nodes in this graph. Otherwise the graph fails with `"invalid node id"`.
- `target` must be built with the same rows and columns as `pred`. Otherwise the graph fails with `"mse: pred and target differ in shape"`.
- The mean divides by rows times columns, not by rows. With 2 outputs for each sample, the loss is half what a sum over each sample's outputs would give.

### Usage

#### Predict where a ball will land

The paddle example reads 2 floats about the ball and gives 1 number, the height where it lands. See [`examples/3ds-paddle/paddle.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-paddle/paddle.c).

```c
int in = mlp_input(g, 16, 2);
int target = mlp_input(g, 16, 1);
int hidden = mlp_relu(g, mlp_dense(g, in, 64));
int pred = mlp_dense(g, hidden, 1);
int loss = mlp_mse(g, pred, target);
```
