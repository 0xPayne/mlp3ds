---
title: "Overview"
description: "Every function in mlp3ds.h, grouped by what it does."
---

The whole C API is in one header, [`include/mlp3ds.h`](https://github.com/0xPayne/mlp3ds/blob/main/include/mlp3ds.h). This page lists every function in it and the rules that apply to all of them.

## Functions

| Function | What it does |
|---|---|
| [`mlp_new`](/mlp3ds/reference/graphs/#mlp_new) | Makes an empty graph. |
| [`mlp_free`](/mlp3ds/reference/graphs/#mlp_free) | Frees a graph and everything in it. |
| [`mlp_error`](/mlp3ds/reference/graphs/#mlp_error) | Returns the graph's first error message, or `NULL`. |
| [`mlp_input`](/mlp3ds/reference/building/#mlp_input) | Adds a node that holds the samples you give the network. |
| [`mlp_dense`](/mlp3ds/reference/building/#mlp_dense) | Adds a dense layer, `x W + b`. |
| [`mlp_relu`](/mlp3ds/reference/building/#mlp_relu-mlp_leaky_relu-mlp_sigmoid-mlp_tanh) | Adds `max(x, 0)` for each number. |
| [`mlp_leaky_relu`](/mlp3ds/reference/building/#mlp_relu-mlp_leaky_relu-mlp_sigmoid-mlp_tanh) | Adds `x`, or `0.01 x` below zero, for each number. |
| [`mlp_sigmoid`](/mlp3ds/reference/building/#mlp_relu-mlp_leaky_relu-mlp_sigmoid-mlp_tanh) | Adds `1 / (1 + e^-x)` for each number. |
| [`mlp_tanh`](/mlp3ds/reference/building/#mlp_relu-mlp_leaky_relu-mlp_sigmoid-mlp_tanh) | Adds `tanh(x)` for each number. |
| [`mlp_softmax`](/mlp3ds/reference/building/#mlp_softmax) | Adds a node that turns each row into probabilities that sum to 1. |
| [`mlp_softmax_xent`](/mlp3ds/reference/losses/#mlp_softmax_xent) | Adds a loss for a network that picks a class. |
| [`mlp_mse`](/mlp3ds/reference/losses/#mlp_mse) | Adds a loss for a network that gives numbers. |
| [`mlp_param`](/mlp3ds/reference/building/#mlp_param) | Adds a matrix of weights that starts at zero. |
| [`mlp_matmul`](/mlp3ds/reference/building/#mlp_matmul) | Adds a matrix product, `a b`. |
| [`mlp_add_bias`](/mlp3ds/reference/building/#mlp_add_bias) | Adds a one-row bias to every row of a node. |
| [`mlp_set_batch`](/mlp3ds/reference/running/#mlp_set_batch) | Sets how many samples of every input to use. |
| [`mlp_forward`](/mlp3ds/reference/running/#mlp_forward) | Runs the network up to a node. |
| [`mlp_data`](/mlp3ds/reference/running/#mlp_data) | Returns a pointer to a node's values. |
| [`mlp_rows`](/mlp3ds/reference/running/#mlp_rows-and-mlp_cols) | Returns the rows a node uses now. |
| [`mlp_cols`](/mlp3ds/reference/running/#mlp_rows-and-mlp_cols) | Returns a node's columns. |
| [`mlp_argmax`](/mlp3ds/reference/running/#mlp_argmax) | Returns the column of the largest value in a row. |
| [`mlp_backward`](/mlp3ds/reference/training/#mlp_backward) | Computes the gradients of a loss. |
| [`mlp_adam`](/mlp3ds/reference/training/#mlp_adam) | Takes one Adam training step. |
| [`mlp_sgd`](/mlp3ds/reference/training/#mlp_sgd) | Takes one SGD training step, with momentum. |
| [`mlp_grad`](/mlp3ds/reference/training/#mlp_grad) | Returns a pointer to a node's gradients. |
| [`mlp_save`](/mlp3ds/reference/saving/#mlp_save) | Writes every weight to a file. |
| [`mlp_load`](/mlp3ds/reference/saving/#mlp_load) | Reads every weight from a file. |
| [`mlp_save_size`](/mlp3ds/reference/saving/#mlp_save_size) | Returns the bytes a save takes. |
| [`mlp_save_mem`](/mlp3ds/reference/saving/#mlp_save_mem) | Writes every weight to a buffer. |
| [`mlp_load_mem`](/mlp3ds/reference/saving/#mlp_load_mem) | Reads every weight from memory. |
| [`mlp_copy_params`](/mlp3ds/reference/saving/#mlp_copy_params) | Copies every weight from one graph into another. |
| [`mlp_bytes`](/mlp3ds/reference/graphs/#mlp_bytes) | Returns the bytes of memory a graph holds. |

The bytes that `mlp_save` writes are on [Weight file format](/mlp3ds/reference/file-format/). The Python tool that writes weight files from PyTorch or Keras is on [export_mlp3.py](/mlp3ds/reference/export-tool/).

## Graphs and nodes

A network lives in a graph, an `mlp_graph`. The header declares `mlp_graph` without its fields, so you only ever hold an `mlp_graph *` from `mlp_new`.

Every function except `mlp_new` and `mlp_copy_params` takes the graph as its first argument, `g`. The parameter lists on these pages leave `g` out. Every function except `mlp_free` needs a graph from `mlp_new`, and none of them checks for `NULL`.

Each builder, such as `mlp_dense`, adds nodes to the graph and returns a node id, an `int`. Ids count up from 0 in the order you build, and that order is the order `mlp_forward` runs them in. `mlp_dense` adds four nodes, so its ids skip by 4.

A node is a matrix of floats, `rows` by `cols`, with one sample per row. Its values sit row after row, so the value at row `i`, column `j` is at index `i * cols + j`.

The weights live in `mlp_param` nodes. Each `mlp_dense` makes two of them. Nothing allocates after you build, except `mlp_save` and `mlp_load`, which allocate a buffer for the length of the call.

## Errors

A builder that gets a bad argument records an error message in the graph and returns -1. The graph has failed from then on.

Every node argument of a builder must be an id from this graph. Any other id, -1 included, fails the graph with `"invalid node id"`. The other errors are under each function's caveats, and the [error messages](/mlp3ds/reference/graphs/#error-messages) table lists them all.

Once the graph has failed:

- Every builder returns -1.
- `mlp_set_batch`, `mlp_forward`, `mlp_backward`, `mlp_adam`, and `mlp_sgd` do nothing.
- `mlp_save_size` returns 0, and `mlp_save`, `mlp_load`, `mlp_save_mem`, `mlp_load_mem`, and `mlp_copy_params` return -1.

You don't need to check every call. Build the whole network, then [check `mlp_error` once](/mlp3ds/reference/graphs/#check-the-network-once-you-build-it). The graph keeps the first error and never clears it. To recover, free the graph and build a new one.

Builders, `mlp_set_batch`, and `mlp_backward` are the only functions that record errors. A failed save, load, or copy returns -1, records nothing, and leaves the graph working.

## Troubleshooting

- [The loss turns into NaN](/mlp3ds/reference/losses/#the-loss-turns-into-nan).
- [The loss stays at 0](/mlp3ds/reference/losses/#the-loss-stays-at-0).
- [The loss stops falling early](/mlp3ds/reference/losses/#the-loss-stops-falling-early).
- [The loss falls, but the network picks the wrong class](/mlp3ds/reference/losses/#the-loss-falls-but-the-network-picks-the-wrong-class).
- [The loss doesn't change between steps](/mlp3ds/reference/training/#the-loss-doesnt-change-between-steps).
- [The program crashes in `memcpy(mlp_data(...))`](/mlp3ds/reference/running/#the-program-crashes-in-memcpymlp_data).
- [The network gives the same answer for every sample](/mlp3ds/reference/running/#the-network-gives-the-same-answer-for-every-sample).
- [`mlp_load` returns -1](/mlp3ds/reference/saving/#mlp_load-returns--1).

## Version macros

The header defines the version of the library it belongs to.

| Macro | Value |
|---|---|
| `MLP3DS_VERSION_MAJOR` | `0` |
| `MLP3DS_VERSION_MINOR` | `5` |
| `MLP3DS_VERSION_PATCH` | `0` |
| `MLP3DS_VERSION` | `"0.5.0"` |

## `MLP3DS_NO_TRAINING`

A macro that leaves the training code out of a build. When you define it for the library's files and for your own:

- The header doesn't declare `mlp_backward`, `mlp_adam`, `mlp_sgd`, or `mlp_grad`, and the library doesn't compile them.
- A graph keeps no gradients and no optimizer state. Each weight takes one float instead of four.
- Weight files stay the same, so a file saved by a training build loads.

[Leave out the training code](/mlp3ds/technical/inference-only/) shows how to set the flag and which library to link. [Speed and memory](/mlp3ds/technical/speed-and-memory/) gives the memory of the example networks with and without the flag.

## Threads

The library has no global state that changes and takes no locks. Two threads can each use their own graph. When two threads use the same graph, such as a training thread and the main loop around [`mlp_copy_params`](/mlp3ds/reference/saving/#mlp_copy_params), hold a lock around each use.
