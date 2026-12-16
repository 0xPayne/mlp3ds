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
| [`mlp_bytes`](/mlp3ds/reference/graphs/#mlp_bytes) | Returns the bytes of memory a graph holds. |
| [`mlp_input`](/mlp3ds/reference/building/#mlp_input) | Adds a node that holds the samples you give the network. |
| [`mlp_dense`](/mlp3ds/reference/building/#mlp_dense) | Adds a dense layer, `x W + b`. |
| [`mlp_relu`](/mlp3ds/reference/building/#mlp_relu-mlp_leaky_relu-mlp_sigmoid-mlp_tanh) | Adds `max(x, 0)` for each number. |
| [`mlp_leaky_relu`](/mlp3ds/reference/building/#mlp_relu-mlp_leaky_relu-mlp_sigmoid-mlp_tanh) | Adds `x`, or `0.01 x` below zero, for each number. |
| [`mlp_sigmoid`](/mlp3ds/reference/building/#mlp_relu-mlp_leaky_relu-mlp_sigmoid-mlp_tanh) | Adds `1 / (1 + e^-x)` for each number. |
| [`mlp_tanh`](/mlp3ds/reference/building/#mlp_relu-mlp_leaky_relu-mlp_sigmoid-mlp_tanh) | Adds `tanh(x)` for each number. |
| [`mlp_softmax`](/mlp3ds/reference/building/#mlp_softmax) | Adds a node that turns each row into probabilities that sum to 1. |
| [`mlp_param`](/mlp3ds/reference/building/#mlp_param) | Adds a matrix of weights that starts at zero. |
| [`mlp_matmul`](/mlp3ds/reference/building/#mlp_matmul) | Adds a matrix product, `a b`. |
| [`mlp_add_bias`](/mlp3ds/reference/building/#mlp_add_bias) | Adds a one-row bias to every row of a node. |
| [`mlp_softmax_xent`](/mlp3ds/reference/losses/#mlp_softmax_xent) | Adds a loss for picking a class. |
| [`mlp_mse`](/mlp3ds/reference/losses/#mlp_mse) | Adds a loss for predicting numbers. |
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

The bytes that `mlp_save` writes are on [Weight file format](/mlp3ds/reference/file-format/). The Python tool that writes weight files from PyTorch or Keras is on [export_mlp3.py](/mlp3ds/reference/export-tool/).

## Graphs and nodes

A network lives in a graph, an `mlp_graph`. The header declares `mlp_graph` without its fields, so you only ever hold an `mlp_graph *` from `mlp_new`.

Every function except `mlp_free` needs a graph from `mlp_new`. None of them checks for `NULL`.

Each builder, such as `mlp_dense`, adds nodes to the graph and returns a node id, an `int`. Ids count up from 0 in the order you build, and that order is the order `mlp_forward` runs them in. `mlp_dense` adds four nodes, so its ids skip by 4.

A node is a matrix of floats, `rows` by `cols`, with one sample per row. Its values sit row after row, so the value at row `i`, column `j` is at index `i * cols + j`.

The weights live in `mlp_param` nodes. Each `mlp_dense` makes two of them. Nothing allocates after you build, except `mlp_save` and `mlp_load`, which allocate a buffer for the length of the call.

## Errors

A builder that gets a bad argument records an error message in the graph and returns -1. From then on:

- Every builder returns -1.
- `mlp_set_batch`, `mlp_forward`, `mlp_backward`, `mlp_adam`, and `mlp_sgd` do nothing.
- `mlp_save_size` returns 0, and `mlp_save`, `mlp_load`, `mlp_save_mem`, `mlp_load_mem`, and `mlp_copy_params` return -1.

So you don't check every call. Build the whole network, then check [`mlp_error`](/mlp3ds/reference/graphs/#mlp_error) once:

```c
mlp_graph *g = mlp_new(42);
int x = mlp_input(g, 1, 2);
int probs = mlp_softmax(g, mlp_dense(g, mlp_relu(g, mlp_dense(g, x, 8)), 2));
if (mlp_error(g)) {
    printf("%s\n", mlp_error(g));   /* such as "invalid node id" */
    mlp_free(g);
    return 1;
}
```

The graph keeps the first error and never clears it. To recover, free the graph and build a new one.

Builders and `mlp_backward` are the only functions that record errors. A failed save, load, or copy returns -1, records nothing, and leaves the graph working. The [error messages](/mlp3ds/reference/graphs/#error-messages) table lists every message and its cause.

## Version macros

The header defines the version of the library it belongs to.

| Macro | Value |
|---|---|
| `MLP3DS_VERSION_MAJOR` | `0` |
| `MLP3DS_VERSION_MINOR` | `5` |
| `MLP3DS_VERSION_PATCH` | `0` |
| `MLP3DS_VERSION` | `"0.5.0"` |

## Building without training

Define `MLP3DS_NO_TRAINING` to leave out the training code, for a program that only runs a network:

```make
CFLAGS	+=	-DMLP3DS_NO_TRAINING
```

With the flag:

- `mlp_backward`, `mlp_adam`, `mlp_sgd`, and `mlp_grad` are not declared or compiled. A call to one of them fails to build.
- Graphs keep no gradients and no optimizer state. The weights take about a quarter of the memory. A one-sample digit network drops from 1,597 KB to 403 KB.
- Weight files are the same. A graph built with the flag loads a file that a training build saved.

**Define the flag for the library's files and your own alike.** The header reads it to hide the training functions, and `src/` reads it to skip the gradient buffers. If only your files see it, graphs still allocate gradients. With the installed library, link `-lmlp3ds-infer` instead of `-lmlp3ds`, and keep the `CFLAGS` line.

## Threads

The library has no global state that changes and takes no locks. Two threads can each use their own graph. When two threads use the same graph, such as a training thread and the main loop around [`mlp_copy_params`](/mlp3ds/reference/saving/#mlp_copy_params), hold a lock around each use.
