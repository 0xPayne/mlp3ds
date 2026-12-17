---
title: "Losses"
description: "The loss functions a graph can train against."
---

A loss is one number that says how far the network's outputs are from the right answers. Training changes the weights to make it smaller. Each function here adds a 1x1 loss node. Pass its id to [`mlp_forward`](/mlp3ds/reference/running/#mlp_forward) and [`mlp_backward`](/mlp3ds/reference/training/#mlp_backward).

## `mlp_softmax_xent`

Adds a loss for a network that picks a class, the mean cross-entropy of `softmax(logits)` against the labels.

```c
int mlp_softmax_xent(mlp_graph *g, int logits, int labels);
```

### Parameters

- `logits`: The raw outputs before softmax, one row per sample and one column per class. It is usually the last `mlp_dense`.
- `labels`: The right answers, the same shape as `logits`, usually an input. Each row is one-hot, with 1 in the column of the right class and 0 elsewhere. Any row of probabilities that sums to 1 also works.

### Returns

The id of a 1x1 node, or -1 if the graph has failed. After `mlp_forward`, `mlp_data(g, loss)[0]` holds the loss averaged over the samples.

### Caveats

- `labels` must be built with the same rows and columns as `logits`. Otherwise the graph fails with `"softmax_xent: logits and labels differ in shape"`.
- Pass the logits, not an `mlp_softmax` node. The loss applies softmax itself, so a softmax node gets softmax twice and the loss [stops falling early](/mlp3ds/reference/losses/#the-loss-stops-falling-early).
- The average covers the rows in use. After `mlp_set_batch(g, n)`, only the first `n` samples count.

### Usage

#### Build a network that picks one of 3 classes

Build the labels as an input with one row per sample and one column per class.

```c
int x = mlp_input(g, 16, 60);
int y = mlp_input(g, 16, 3);
int logits = mlp_dense(g, mlp_relu(g, mlp_dense(g, x, 32)), 3);
int loss = mlp_softmax_xent(g, logits, y);
```

#### Write one-hot labels

Zero the labels, then put a 1 in the column of each sample's class, where `classes[i]` is the class of sample `i`.

```c
float *labels = mlp_data(g, y);
memset(labels, 0, 16 * 3 * sizeof(float));
for (int i = 0; i < 16; i++)
    labels[i * 3 + classes[i]] = 1.0f;
```

## `mlp_mse`

Adds a loss for a network that gives numbers, the mean squared error of `pred` against `target`.

```c
int mlp_mse(mlp_graph *g, int pred, int target);
```

### Parameters

- `pred`: The network's output, usually an `mlp_dense` with no activation after it.
- `target`: The numbers each sample should give, the same shape as `pred`, usually an input.

### Returns

The id of a 1x1 node, or -1 if the graph has failed. After `mlp_forward`, `mlp_data(g, loss)[0]` holds the mean of `(pred - target)^2` over every number in the rows in use. This matches PyTorch's `nn.MSELoss`.

### Caveats

- `target` must be built with the same rows and columns as `pred`. Otherwise the graph fails with `"mse: pred and target differ in shape"`.
- The loss divides the sum of the squares by the rows in use times the columns. PyTorch's `nn.MSELoss(reduction="sum")` doesn't divide, so it gives `rows * cols` times this value.

### Usage

#### Build a network that finds where a ball lands

The paddle example reads 2 floats about the ball and gives 1 number, the height where it lands. See [`examples/3ds-paddle/paddle.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-paddle/paddle.c).

```c
int in = mlp_input(g, 16, 2);
int target = mlp_input(g, 16, 1);
int hidden = mlp_relu(g, mlp_dense(g, in, 64));
int pred = mlp_dense(g, hidden, 1);
int loss = mlp_mse(g, pred, target);
```

## Troubleshooting

### The loss turns into NaN

Two causes turn the loss into `nan`.

The first is a learning rate too high for `mlp_sgd`. Each step moves the weights too far, so the loss grows until it reaches `inf` and then turns into `nan`. Every later step gives `nan` too. With `mlp_softmax_xent`, or with `mlp_adam`, a rate that is too high makes the loss grow but stay finite.

Free the graph, build a new one, and train with a rate 10 times lower. With `mlp_sgd`, loading saved weights into the same graph isn't enough, because the velocity it keeps in the graph is `nan` too.

The second is a sample that holds `inf` or `nan`. A sample of all zeros divided by its RMS gives `nan`, for example. [`examples/3ds-gesture/gesture.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-gesture/gesture.c) adds `1e-6f` to the RMS before it divides, so the RMS is never 0. Behind an `mlp_relu`, a `nan` can make [the loss stop falling](/mlp3ds/reference/losses/#the-loss-stops-falling-early) instead, because the ReLU turns `nan` into 0. Check the inputs with `isfinite` from `<math.h>` before `mlp_forward`, where `in` is the input's `mlp_data` and the batch holds 16 samples of 60 floats:

```c
for (int i = 0; i < 16 * 60; i++)
    if (!isfinite(in[i]))
        printf("sample %d holds %g\n", i / 60, in[i]);
```

One training step on such a sample puts `nan` into the weights. After that, the graph stays broken even when every later sample is clean. Free the graph and build a new one.

### The loss stays at 0

Two causes give a loss that reads 0 on every step. The first is a graph that failed before the first `mlp_forward`. A failed graph runs nothing, and a loss node starts at zero. Print `mlp_error(g)` to see why it failed.

The second happens only with `mlp_softmax_xent`, and it means the labels are all zero. A row of zero labels gives a loss of 0 whatever the network outputs, so training has nothing to make smaller. Labels are an input, and an input starts at zero, so you get this when you never write the labels.

Write a one-hot row for each sample before `mlp_forward`, as [Write one-hot labels](/mlp3ds/reference/losses/#write-one-hot-labels) does.

### The loss stops falling early

Three causes stop the loss above 0.

The first is an `mlp_softmax` node passed to `mlp_softmax_xent`. The loss then applies softmax twice, and it can't fall below `ln(1 + (n - 1) / e)` for `n` classes. That floor is 0.31 for 2 classes, 0.55 for 3, and 1.46 for 10. `mlp_argmax` can still pick the right classes. Pass the logits instead.

The second is a learning rate so high that every `mlp_relu` gives 0 for every sample. No gradient passes back through a ReLU that gives 0, so training stops. The network gives the same output for every sample, and `mlp_data` on the ReLU node holds only zeros. With `mlp_mse`, that output is the mean of the targets. Free the graph, build a new one, and train with a lower rate.

The third is a sample that holds `nan`, in a network whose first hidden layer is `mlp_relu`. The ReLU turns `nan` into 0, so the loss stays finite. The `nan` still reaches the weights, and the loss stops falling. Find the sample and rebuild the graph as [The loss turns into NaN](/mlp3ds/reference/losses/#the-loss-turns-into-nan) shows.

### The loss falls, but the network picks the wrong class

The labels hold class numbers, not one-hot rows. A line such as `labels[i * 3] = classes[i]` writes the class number into column 0. Each sample of class 0 then gets a row of zeros, and every other sample points at column 0. The loss falls close to 0 while `mlp_argmax` gets most samples wrong.

Write a 1 in the column of each sample's class, as [Write one-hot labels](/mlp3ds/reference/losses/#write-one-hot-labels) does.
