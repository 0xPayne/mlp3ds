---
title: "Building a network"
description: "The functions that add inputs, layers and activations to a graph."
---

These functions add nodes to a graph. Each one returns the id of the node it adds, or -1 if the graph has failed. Build the whole network once, then check [`mlp_error`](/mlp3ds/reference/graphs/#mlp_error).

A builder that reads other nodes, such as `mlp_dense` reading `x`, gives a node with the same rows as the node it reads. The rows follow [`mlp_set_batch`](/mlp3ds/reference/running/#mlp_set_batch) at run time.

## `mlp_input`

Adds a node that holds the samples you give the network.

```c
int mlp_input(mlp_graph *g, int rows, int cols);
```

### Parameters

- `g`: The graph to add the input to.
- `rows`: The most samples the input holds at once. Use 1 to run one sample at a time.
- `cols`: The number of floats in each sample.

### Returns

The id of the new node, or -1 if the graph has failed.

### Caveats

- `rows` and `cols` must be at least 1. Otherwise the graph fails with `"shape must be at least 1x1"`.
- `rows` sets the memory of the input and of every node built on it. `mlp_set_batch` can use fewer rows later, never more.
- An input starts at zero, and `mlp_forward` never changes it. Write the samples through `mlp_data` before each `mlp_forward`. If you don't, the network runs the samples you wrote last.

### Usage

#### Make an input for one sample

The gesture example gives its network 60 floats for each sample.

```c
int x = mlp_input(g, 1, 60);
```

#### Make inputs for a training batch

Labels are an input too. Give them the same rows as the samples, one label for each sample.

```c
int x = mlp_input(g, 16, 60);   /* 16 samples of 60 floats */
int y = mlp_input(g, 16, 3);    /* a one-hot label for each, 3 classes */
```

## `mlp_dense`

Adds a dense layer, which multiplies each sample by weights `W` and adds biases `b`, giving `x W + b`.

```c
int mlp_dense(mlp_graph *g, int x, int units);
```

### Parameters

- `g`: The graph to add the layer to.
- `x`: The node the layer reads, such as an input or an activation.
- `units`: How many numbers the layer gives for each sample.

### Returns

The id of the layer's output node, `mlp_rows(g, x)` rows by `units` columns, or -1 if the graph has failed.

### Caveats

- `x` must be a node in this graph. Otherwise the graph fails with `"invalid node id"`.
- `units` must be at least 1. Otherwise the graph fails with `"shape must be at least 1x1"`.
- Each call adds four nodes, in this order: `W`, `b`, `x W`, and `x W + b`. `W` and `b` come from `mlp_param`. `W` is `mlp_cols(g, x)` by `units`, and `b` is 1 by `units`. The returned id is the last, so `W` is node `id - 3` and `b` is node `id - 2`.
- `W` starts at random values, uniform between plus and minus `sqrt(6 / mlp_cols(g, x))`, drawn from the graph's seed. This is called He-uniform. `b` starts at zero.

### Usage

#### Add a hidden layer and an output layer

A hidden layer sits between the input and the output, usually with an activation after it. This network gives 3 numbers for each sample of 60 floats.

```c
int x = mlp_input(g, 1, 60);
int hidden = mlp_relu(g, mlp_dense(g, x, 32));
int logits = mlp_dense(g, hidden, 3);
```

## `mlp_relu`, `mlp_leaky_relu`, `mlp_sigmoid`, `mlp_tanh`

Each adds a node that applies an activation function to every number of `x` on its own.

```c
int mlp_relu(mlp_graph *g, int x);
int mlp_leaky_relu(mlp_graph *g, int x);
int mlp_sigmoid(mlp_graph *g, int x);
int mlp_tanh(mlp_graph *g, int x);
```

| Function | Each number `x` becomes | Range of the result |
|---|---|---|
| `mlp_relu` | `x` above zero, 0 otherwise | 0 and up |
| `mlp_leaky_relu` | `x` above zero, `0.01 x` otherwise | any number |
| `mlp_sigmoid` | `1 / (1 + e^-x)` | between 0 and 1 |
| `mlp_tanh` | `tanh(x)` | between -1 and 1 |

### Parameters

- `g`: The graph to add the node to.
- `x`: The node to apply the function to, usually an `mlp_dense`.

### Returns

The id of the new node, the same shape as `x`, or -1 if the graph has failed.

### Caveats

- `x` must be a node in this graph. Otherwise the graph fails with `"invalid node id"`.
- The leaky ReLU slope is fixed at 0.01. A PyTorch `nn.LeakyReLU` with another slope has no match, and [`export`](/mlp3ds/reference/export-tool/#export) stops with an error.

### Usage

#### Put an activation after a hidden layer

Wrap the dense layer in the activation.

```c
int hidden = mlp_tanh(g, mlp_dense(g, x, 32));
```

## `mlp_softmax`

Adds a node that turns each row into probabilities that sum to 1.

```c
int mlp_softmax(mlp_graph *g, int x);
```

### Parameters

- `g`: The graph to add the node to.
- `x`: The node to turn into probabilities. It is usually the last `mlp_dense`, which gives raw scores called logits, one column for each class.

### Returns

The id of the new node, the same shape as `x`, or -1 if the graph has failed.

### Caveats

- `x` must be a node in this graph. Otherwise the graph fails with `"invalid node id"`.
- Don't pass the softmax node to `mlp_softmax_xent`. That loss applies softmax itself, so it would apply softmax twice and measure the wrong thing. Build the softmax and the loss from the same logits.
- `mlp_argmax` picks the same column on the softmax as on its logits. If you only need the class, you can skip the softmax.

### Usage

#### Read probabilities and train on the same logits

Run `probs` to read the answer. Run `loss` to train.

```c
int logits = mlp_dense(g, hidden, 3);
int probs = mlp_softmax(g, logits);
int loss = mlp_softmax_xent(g, logits, y);
```

## `mlp_param`

Adds a matrix of weights that training changes, starting at zero.

```c
int mlp_param(mlp_graph *g, int rows, int cols);
```

### Parameters

- `g`: The graph to add the param to.
- `rows`: The rows of the matrix.
- `cols`: The columns of the matrix.

### Returns

The id of the new node, or -1 if the graph has failed.

### Caveats

- `rows` and `cols` must be at least 1. Otherwise the graph fails with `"shape must be at least 1x1"`.
- A param starts at zero, whatever the seed. To start it at other values, write them through `mlp_data`.
- `mlp_adam` and `mlp_sgd` change every param in the graph. `mlp_save`, `mlp_load`, and `mlp_copy_params` handle every param, in the order you made them. Adding a param changes the weight file, so files saved before it no longer load.

### Usage

#### Build a dense layer by hand

These three lines make the same nodes as `mlp_dense(g, x, 32)`, and save the same weight file layout. The difference is that `w` starts at zero.

```c
int w = mlp_param(g, 60, 32);
int b = mlp_param(g, 1, 32);
int h = mlp_add_bias(g, mlp_matmul(g, x, w), b);
```

## `mlp_matmul`

Adds a node that multiplies `a` by the matrix `b`.

```c
int mlp_matmul(mlp_graph *g, int a, int b);
```

### Parameters

- `g`: The graph to add the node to.
- `a`: The left matrix, one sample per row, such as an input or an activation.
- `b`: The right matrix, usually an `mlp_param`. Its rows must equal the columns of `a`.

### Returns

The id of the new node, `mlp_rows(g, a)` rows by `mlp_cols(g, b)` columns, or -1 if the graph has failed.

### Caveats

- `a` and `b` must be nodes in this graph. Otherwise the graph fails with `"invalid node id"`.
- The columns of `a` must equal the rows `b` was built with. Otherwise the graph fails with `"matmul: inner dimensions differ"`.
- The rows of the result follow the rows of `a`.

### Usage

#### Multiply by weights with no bias

```c
int w = mlp_param(g, 32, 3);
int scores = mlp_matmul(g, hidden, w);
```

## `mlp_add_bias`

Adds a node that adds a one-row bias to every row of `x`.

```c
int mlp_add_bias(mlp_graph *g, int x, int bias);
```

### Parameters

- `g`: The graph to add the node to.
- `x`: The node to add the bias to.
- `bias`: A node built with 1 row and the same columns as `x`, usually an `mlp_param`.

### Returns

The id of the new node, the same shape as `x`, or -1 if the graph has failed.

### Caveats

- `x` and `bias` must be nodes in this graph. Otherwise the graph fails with `"invalid node id"`.
- `bias` must be built with 1 row and the columns of `x`. Otherwise the graph fails with `"add_bias: bias must be 1 x cols(x)"`.

### Usage

#### Add a bias after a matrix product

```c
int w = mlp_param(g, 32, 3);
int b = mlp_param(g, 1, 3);
int logits = mlp_add_bias(g, mlp_matmul(g, hidden, w), b);
```
