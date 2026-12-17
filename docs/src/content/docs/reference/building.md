---
title: "Building a network"
description: "The functions that add inputs, layers and activations to a graph."
---

These functions add nodes to a graph and return the id of the node they add.

A builder that reads other nodes gives a node with the rows of the first node it reads. `mlp_matmul` takes the rows of `a`, for example. Losses are the exception, and give a 1x1 node. When the first node is an input, or is built on one, the rows follow [`mlp_set_batch`](/mlp3ds/reference/running/#mlp_set_batch) at run time.

## `mlp_input`

Adds a node that holds the samples you give the network.

```c
int mlp_input(mlp_graph *g, int rows, int cols);
```

### Parameters

- `rows`: The most samples the input holds at once. Use 1 to run one sample at a time.
- `cols`: The number of floats in each sample.

### Returns

The id of the new node, `rows` by `cols`, or -1 if the graph has failed.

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

- `x`: The node the layer reads, such as an input or an activation.
- `units`: How many numbers the layer gives for each sample.

### Returns

The id of the layer's output node, `mlp_rows(g, x)` rows by `units` columns, or -1 if the graph has failed.

### Caveats

- `units` must be at least 1. Otherwise the graph fails with `"shape must be at least 1x1"`.
- Each call adds four nodes, in this order: `W`, `b`, `x W`, and `x W + b`. `W` and `b` are `mlp_param` nodes. `W` is `mlp_cols(g, x)` by `units`, and `b` is 1 by `units`. The returned id is the last, so `W` is node `id - 3` and `b` is node `id - 2`.
- `W` starts at random values drawn from the graph's seed, uniform between plus and minus `sqrt(6 / mlp_cols(g, x))`, the He-uniform scheme. `b` starts at zero.

### Usage

#### Add a hidden layer and an output layer

This network gives 3 numbers for each sample of 60 floats. [How a graph works](/mlp3ds/technical/how-it-works/) shows the nodes that these calls add.

```c
int x = mlp_input(g, 1, 60);
int hidden = mlp_relu(g, mlp_dense(g, x, 32));
int logits = mlp_dense(g, hidden, 3);
```

## `mlp_relu`, `mlp_leaky_relu`, `mlp_sigmoid`, `mlp_tanh`

Each adds a node that applies an activation function to every number of `x` separately.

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
| `mlp_sigmoid` | `1 / (1 + e^-x)` | 0 to 1, ends included |
| `mlp_tanh` | `tanh(x)` | -1 to 1, ends included |

The ranges include their ends because float32 rounds. On a PC, `mlp_sigmoid` gives exactly 1 from about `x` = 17, and exactly 0 below about `x` = -88.7. `mlp_tanh` gives exactly 1 and -1 from about plus and minus 9.5. The 3DS math library may round at slightly different points.

### Parameters

- `x`: The node to apply the function to, usually an `mlp_dense`.

### Returns

The id of the new node, the same shape as `x`, or -1 if the graph has failed.

### Caveats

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

- `x`: The node to turn into probabilities. It is usually the last `mlp_dense`, whose outputs are the logits, one column for each class.

### Returns

The id of the new node, the same shape as `x`, or -1 if the graph has failed.

### Caveats

- Don't pass an `mlp_softmax` node to `mlp_softmax_xent`. Pass the logits, as [`mlp_softmax_xent`](/mlp3ds/reference/losses/#mlp_softmax_xent) explains.

### Usage

#### Read probabilities and train on the same logits

Build the softmax and the loss from the same logits. `hidden` is the last activation, and `y` is the labels input. Run `probs` to read the answer. Run `loss` to train.

```c
int logits = mlp_dense(g, hidden, 3);
int probs = mlp_softmax(g, logits);
int loss = mlp_softmax_xent(g, logits, y);
```

## `mlp_param`

Adds a matrix of weights that starts at zero.

```c
int mlp_param(mlp_graph *g, int rows, int cols);
```

### Parameters

- `rows`: The rows of the matrix.
- `cols`: The columns of the matrix.

### Returns

The id of the new node, `rows` by `cols`, or -1 if the graph has failed.

### Caveats

- `rows` and `cols` must be at least 1. Otherwise the graph fails with `"shape must be at least 1x1"`.
- The seed doesn't change the zeros. To start at other values, write them through `mlp_data`.
- `mlp_save`, `mlp_load`, and `mlp_copy_params` handle every `mlp_param` node, in the order you made them. Adding one changes the weight file, so files saved before it no longer load.

### Usage

#### Build a dense layer by hand

Except that `w` starts at zero, these three lines make the same nodes and weight file layout as `mlp_dense(g, x, 32)`. `x` is an input of 60 floats.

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

- `a`: The left matrix, one sample per row, such as an input or an activation.
- `b`: The right matrix, usually an `mlp_param` node.

### Returns

The id of the new node, `mlp_rows(g, a)` rows by `mlp_cols(g, b)` columns, or -1 if the graph has failed.

### Caveats

- The columns of `a` must equal the rows `b` was built with. Otherwise the graph fails with `"matmul: inner dimensions differ"`.

### Usage

#### Multiply by weights with no bias

These two lines give 3 numbers for each sample, with no bias. `hidden` is a node with 32 columns, such as `mlp_relu(g, mlp_dense(g, x, 32))`.

```c
int w = mlp_param(g, 32, 3);
int product = mlp_matmul(g, hidden, w);
```

## `mlp_add_bias`

Adds a node that adds a one-row bias to every row of `x`.

```c
int mlp_add_bias(mlp_graph *g, int x, int bias);
```

### Parameters

- `x`: The node to add the bias to.
- `bias`: The bias, usually an `mlp_param` node.

### Returns

The id of the new node, the same shape as `x`, or -1 if the graph has failed.

### Caveats

- `bias` must be built with 1 row and the columns of `x`. Otherwise the graph fails with `"add_bias: bias must be 1 x cols(x)"`.

### Usage

#### Add a bias after a matrix product

These two lines add a bias of 3 numbers to `product` from the [`mlp_matmul` usage](/mlp3ds/reference/building/#multiply-by-weights-with-no-bias).

```c
int b = mlp_param(g, 1, 3);
int logits = mlp_add_bias(g, product, b);
```
