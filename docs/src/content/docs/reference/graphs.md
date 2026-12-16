---
title: "Graphs"
description: "The functions that make, free and check a graph."
---

A graph holds one network: its nodes, their values, and the weights. These functions make a graph, free it, report its first error, and measure its memory.

## `mlp_new`

Makes an empty graph.

```c
mlp_graph *mlp_new(uint32_t seed);
```

### Parameters

- `seed`: The seed for the random starting weights that each `mlp_dense` draws. The same seed and the same builder calls give the same weights on every platform. 0 gives the same weights as 1.

### Returns

A pointer to the new graph. It is never `NULL`. If memory runs out, `mlp_new` returns a graph that has already failed, and `mlp_error` on it returns `"out of memory"`.

### Caveats

- Don't compare the pointer with `NULL` to catch running out of memory. The check never fires. Call `mlp_error` after you build instead.
- The seed only affects `mlp_dense`. A node from `mlp_param` starts at zero whatever the seed.
- Each `mlp_dense` draws its weights from the same sequence, in the order you call it. If you add a layer, or build the layers in another order, the starting weights of the later layers change even with the same seed.

### Usage

#### Make a graph and check it

Build the whole network, then check `mlp_error` once.

```c
mlp_graph *g = mlp_new(42);
int x = mlp_input(g, 1, 60);
int probs = mlp_softmax(g, mlp_dense(g, mlp_relu(g, mlp_dense(g, x, 32)), 3));
if (mlp_error(g)) {
    printf("could not build the network: %s\n", mlp_error(g));
    mlp_free(g);
    return 1;
}
```

#### Start from different weights each run

A fixed seed gives the same starting weights every run. To train from new weights each time on a 3DS, seed from the system tick, as [`examples/3ds-digits/main.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-digits/main.c) does.

```c
mlp_graph *g = mlp_new((uint32_t)svcGetSystemTick());
```

## `mlp_free`

Frees a graph and every buffer in it.

```c
void mlp_free(mlp_graph *g);
```

### Parameters

- `g`: The graph to free. `NULL` and the failed graph that `mlp_new` returns when out of memory are both allowed, and do nothing.

### Returns

Nothing.

### Caveats

- Pointers from `mlp_data` and `mlp_grad` point into the graph. After `mlp_free`, they point at freed memory, so stop using them.

### Usage

#### Rebuild a network

A graph never clears its error, and you can't remove nodes. To change the network, free the graph and build a new one.

```c
mlp_free(g);
g = mlp_new(42);
x = mlp_input(g, 1, 60);
out = mlp_dense(g, mlp_relu(g, mlp_dense(g, x, 64)), 3);
```

## `mlp_error`

Returns the message of the first error the graph hit, or `NULL` if it has not failed.

```c
const char *mlp_error(const mlp_graph *g);
```

### Parameters

- `g`: The graph to check.

### Returns

`NULL` while the graph has not failed. After a failure, the message of the first one, from the table below. The message is a string constant. Don't free it or write to it.

### Caveats

- Only builders and `mlp_backward` record errors. A failed `mlp_save`, `mlp_load`, `mlp_save_mem`, `mlp_load_mem`, or `mlp_copy_params` returns -1 and leaves `mlp_error` unchanged. Check their return values instead.
- The error never clears. Once it is set, builders return -1 and running or training the graph does nothing. Free the graph and build a new one.
- The message describes the first call that failed. Every call after it returns early, so none records a message of its own.

### Error messages

| Message | Cause |
|---|---|
| `out of memory` | `mlp_new` or a builder could not allocate. |
| `shape must be at least 1x1` | `mlp_input` or `mlp_param` got `rows` or `cols` below 1, or `mlp_dense` got `units` below 1. |
| `invalid node id` | A builder got a node id that the graph doesn't have. |
| `matmul: inner dimensions differ` | In `mlp_matmul`, the columns of `a` differ from the rows of `b`. |
| `add_bias: bias must be 1 x cols(x)` | In `mlp_add_bias`, the bias is not 1 row by the columns of `x`. |
| `softmax_xent: logits and labels differ in shape` | In `mlp_softmax_xent`, the logits and the labels have different rows or columns. |
| `mse: pred and target differ in shape` | In `mlp_mse`, the prediction and the target have different rows or columns. |
| `backward needs a 1x1 loss node` | `mlp_backward` got a node that is not 1 by 1. |

### Usage

#### Report why a build failed

Check once, after the last builder.

```c
int loss = mlp_softmax_xent(g, logits, y);
if (mlp_error(g)) {
    printf("%s\n", mlp_error(g));
    return 1;
}
```

## `mlp_bytes`

Returns the bytes of memory the graph holds.

```c
size_t mlp_bytes(const mlp_graph *g);
```

### Parameters

- `g`: The graph to measure.

### Returns

The bytes of the graph's own struct, its node table, and every node's values, gradients, and optimizer state. It returns 0 for the failed graph that `mlp_new` returns when out of memory.

### Caveats

- It counts every node at the rows it was built with. `mlp_set_batch` doesn't change the result.
- It doesn't count `malloc`'s own bookkeeping, or the buffer that `mlp_save` and `mlp_load` allocate for the length of the call.
- A build with `-DMLP3DS_NO_TRAINING` keeps no gradients or optimizer state, so the same network reports less. A one-sample digit network reports 1,597 KB in a training build and 403 KB without training.

### Usage

#### Print what a network costs

Call it after you build. The number stays the same from then on.

```c
printf("the network takes %zu bytes\n", mlp_bytes(g));
```

[Speed and memory](/mlp3ds/technical/speed-and-memory/) lists the cost of the example networks on an Old 3DS.
