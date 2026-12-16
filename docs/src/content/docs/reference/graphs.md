---
title: "Graphs"
description: "The functions that make, free and check a graph."
---

A graph holds one network: its nodes, their values, and the weights. The header declares `mlp_bytes` last, after the saving functions.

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
- The seed affects only `mlp_dense`.
- Each `mlp_dense` draws its weights from the same sequence, in the order you call it. If you add a layer, or build the layers in another order, the starting weights of the later layers change even with the same seed.

### Usage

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

### Returns

Nothing.

### Caveats

- `g` can be `NULL`, or the failed graph that `mlp_new` returns when out of memory. Both do nothing.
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

### Returns

`NULL` while the graph has not failed. After a failure, the message of the first one, from the table below. The message is a string constant. Don't free it or write to it.

### Caveats

- Which functions record an error, and what the graph does after one, is under [Errors](/mlp3ds/reference/#errors).

### Error messages

| Message | Cause |
|---|---|
| `out of memory` | `mlp_new` or a builder could not allocate. |
| `shape must be at least 1x1` | `mlp_input` or `mlp_param` got `rows` or `cols` below 1, or `mlp_dense` got `units` below 1. |
| `invalid node id` | A builder got a node id that the graph doesn't have, such as -1. |
| `matmul: inner dimensions differ` | In `mlp_matmul`, the columns of `a` differ from the rows of `b`. |
| `add_bias: bias must be 1 x cols(x)` | In `mlp_add_bias`, the bias is not 1 row by the columns of `x`. |
| `softmax_xent: logits and labels differ in shape` | In `mlp_softmax_xent`, the logits and the labels have different rows or columns. |
| `mse: pred and target differ in shape` | In `mlp_mse`, the prediction and the target have different rows or columns. |
| `backward needs a 1x1 loss node` | `mlp_backward` got a node that is not 1 by 1. |
| `backward needs a computed loss, not an input or param` | `mlp_backward` got an input or an `mlp_param` node. |

### Usage

#### Check the network once you build it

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

## `mlp_bytes`

Returns the bytes of memory the graph holds.

```c
size_t mlp_bytes(const mlp_graph *g);
```

### Returns

The bytes of the graph's own struct, its node table, and every node's values, gradients, and optimizer state. It returns 0 for the failed graph that `mlp_new` returns when out of memory.

### Caveats

- It counts every node at the rows it was built with. `mlp_set_batch` doesn't change the result.
- It doesn't count `malloc`'s own bookkeeping, or the buffer that `mlp_save` and `mlp_load` allocate for the length of the call.
- A build with [`MLP3DS_NO_TRAINING`](/mlp3ds/reference/#mlp3ds_no_training) keeps no gradients or optimizer state, so the same network reports less. [Speed and memory](/mlp3ds/technical/speed-and-memory/) gives the numbers for the example networks.

### Usage

#### Print what a network costs

Call it after you build. The number stays the same from then on.

```c
printf("the network takes %zu bytes\n", mlp_bytes(g));
```
