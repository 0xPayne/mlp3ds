---
title: "Running a network"
description: "The functions that run a graph forward and read its values."
---

Running a network, also called inference, computes its outputs from the samples you wrote into its inputs.

## `mlp_set_batch`

Sets how many samples of every input the next `mlp_forward` and `mlp_backward` use.

```c
void mlp_set_batch(mlp_graph *g, int rows);
```

### Parameters

- `rows`: The number of samples to use, counted from the first row.

### Returns

Nothing.

### Caveats

- Each input uses at most the rows it was built with. A larger `rows` uses all of them, and the buffers never grow.
- `rows` applies to every input at once, labels and targets included. Write that many rows into each.
- `rows` must be at least 1. Otherwise the graph fails with `"batch needs at least 1 row"`.
- The setting lasts until the next call.

### Usage

#### Run one sample on a training graph

A graph built for 16 samples can run one, so you don't need a second graph to answer during play. [`examples/3ds-paddle/paddle.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-paddle/paddle.c) runs one sample this way. `in` is the input, `pred` is the output, and `ball` holds the sample's 2 floats.

```c
mlp_set_batch(g, 1);
memcpy(mlp_data(g, in), ball, 2 * sizeof(float));
mlp_forward(g, pred);
float landing = mlp_data(g, pred)[0];
```

#### Train on fewer samples than the batch holds

Before you have 16 samples, train on the ones you have. `count` is the number of samples you have recorded. Skip the step while `count` is 0, because a batch of 0 rows fails the graph.

```c
if (count > 0) {
    mlp_set_batch(g, count);
    mlp_forward(g, loss);
    mlp_backward(g, loss);
    mlp_adam(g, 0.01f);
}
```

## `mlp_forward`

Runs the network, computing every node up to and including `node`.

```c
void mlp_forward(mlp_graph *g, int node);
```

### Parameters

- `node`: The node whose values you want, such as a softmax or a loss.

### Returns

Nothing. Read the results with `mlp_data`.

### Caveats

- Write the inputs through `mlp_data` first. To run a loss, write its labels or targets too.
- It computes every node whose id is at most `node`, not only the nodes that `node` reads. If you build the softmax before the loss, `mlp_forward(g, loss)` fills both, and `mlp_forward(g, probs)` skips the loss.
- An id the graph doesn't have, -1 included, makes it do nothing. It records no error.

### Usage

#### Run the network on one sample

Write the sample, run the network, and read the class it picked. `sample` is an array of 60 floats, and `probs` is an `mlp_softmax` node.

```c
memcpy(mlp_data(g, x), sample, sizeof sample);
mlp_forward(g, probs);
int answer = mlp_argmax(g, probs, 0);
```

## `mlp_data`

Returns a pointer to a node's values. You write inputs through it and read outputs from it.

```c
float *mlp_data(mlp_graph *g, int node);
```

### Parameters

- `node`: The node to get the values of.

### Returns

A pointer to the node's floats, row after row. The value at row `i`, column `j` is at index `i * mlp_cols(g, node) + j`. It returns `NULL` for an id the graph doesn't have.

### Caveats

- The buffer holds the rows the node was built with, times its columns, even after `mlp_set_batch` lowers `mlp_rows`. No function returns the built rows, so keep the number you passed to `mlp_input`.
- A computed node holds the values from the last `mlp_forward` that reached it, and zeros before the first. Read it after `mlp_forward`.
- The pointer stays valid until `mlp_free`. Building more nodes, `mlp_set_batch`, and `mlp_load` don't move it, so you can keep it.
- Writing into an `mlp_param` node changes those weights. The next `mlp_forward` uses the new values.

### Usage

#### Write a batch of samples

Copy each sample into its own row. `x` is an input of 16 rows and 60 columns, and `samples` holds 16 samples of 60 floats.

```c
float *in = mlp_data(g, x);
for (int i = 0; i < 16; i++)
    memcpy(in + i * 60, samples[i], 60 * sizeof(float));
```

#### Read every probability

Run the network, then print one probability for each of the 3 classes, where `probs` is an `mlp_softmax` node.

```c
mlp_forward(g, probs);
const float *p = mlp_data(g, probs);
for (int c = 0; c < 3; c++)
    printf("class %d: %.3f\n", c, p[c]);
```

## `mlp_rows` and `mlp_cols`

Return the number of rows a node uses now, and its number of columns.

```c
int mlp_rows(const mlp_graph *g, int node);
int mlp_cols(const mlp_graph *g, int node);
```

### Parameters

- `node`: The node to measure.

### Returns

`mlp_rows` returns the rows the node uses now. For an input, and for a node built on one, that number follows `mlp_set_batch`. An `mlp_param` node and a loss keep the rows they were built with. `mlp_cols` returns the columns. Both return 0 for an id the graph doesn't have.

### Usage

#### Print the class of every sample in a batch

The loop stops at `mlp_rows`, so it covers only the rows that `mlp_set_batch` left in use. `probs` is an `mlp_softmax` node.

```c
mlp_forward(g, probs);
for (int i = 0; i < mlp_rows(g, probs); i++)
    printf("sample %d is class %d\n", i, mlp_argmax(g, probs, i));
```

## `mlp_argmax`

Returns the column of the largest value in one row of a node. When the node is a softmax, that column is the class the network picked.

```c
int mlp_argmax(const mlp_graph *g, int node, int row);
```

### Parameters

- `node`: The node to read, usually a softmax or the logits before it.
- `row`: The sample, counted from 0.

### Returns

A column from 0 to `mlp_cols(g, node) - 1`. It returns -1 if the graph has no such node, or if `row` is below 0 or not below `mlp_rows(g, node)`.

### Caveats

- It reads the node's current values and doesn't run the network. Call `mlp_forward` first.
- When two columns tie for the largest value, it returns the lower one.
- The row limit follows `mlp_set_batch`. After `mlp_set_batch(g, 1)`, row 1 returns -1.
- The softmax and its logits give the same column, because softmax keeps the order of each row.

### Usage

#### Count the right answers in a batch

Compare the column that `mlp_argmax` picks with each sample's class, where `classes[i]` is the class of sample `i`.

```c
mlp_forward(g, probs);
int right = 0;
for (int i = 0; i < 16; i++)
    right += mlp_argmax(g, probs, i) == classes[i];
printf("%d of 16 right\n", right);
```

## Troubleshooting

### The program crashes in `memcpy(mlp_data(...))`

A builder failed, so the id you passed to `mlp_data` is -1. `mlp_data(g, -1)` returns `NULL`, and `memcpy` writes through it. After one builder fails, every later builder returns -1 too. Check `mlp_error` once after you build, as [Check the network once you build it](/mlp3ds/reference/graphs/#check-the-network-once-you-build-it) shows, and stop if it isn't `NULL`.

### The network gives the same answer for every sample

Usually the network runs on inputs that hold the same values for every sample, often zeros. Two mistakes cause this:

- The program never writes the inputs. An input starts at zero, so the network runs on zeros.
- The copy takes `sizeof` of a pointer. When `sample` is a `float *`, such as a function parameter, `sizeof sample` is 4 on a 3DS, so `memcpy` copies one float. The `sizeof sample` in [Run the network on one sample](/mlp3ds/reference/running/#run-the-network-on-one-sample) works because `sample` is an array there. Write the size out, such as `60 * sizeof(float)`.

If the inputs do differ, two other causes give the same answer for every sample. The graph failed after you built it, for example from `mlp_set_batch(g, 0)`, so `mlp_forward` does nothing and the outputs keep their old values. Print `mlp_error(g)`. Or training ended with every `mlp_relu` giving 0, as [The loss stops falling early](/mlp3ds/reference/losses/#the-loss-stops-falling-early) describes.
