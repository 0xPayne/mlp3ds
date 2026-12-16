---
title: "Training"
description: "The functions that compute gradients and update the weights."
---

Training changes a network's weights so its loss gets smaller. One training step is three calls: [`mlp_forward`](/mlp3ds/reference/running/#mlp_forward) on the loss, `mlp_backward`, and an optimizer step, `mlp_adam` or `mlp_sgd`. `mlp_backward` computes the gradients, which say for each weight how much the loss grows when that weight grows. The optimizer moves each weight the other way.

Both optimizers follow the same rules:

- They use the gradients that the last `mlp_backward` left. A second step without a new `mlp_backward` applies the same gradients again.
- They change every `mlp_param` node in the graph, including any that the loss doesn't read.
- `mlp_sgd` keeps its velocity in the buffer where `mlp_adam` keeps its first average. If you switch from Adam to SGD partway through training, SGD starts from Adam's average as its velocity. Use one optimizer for each graph.

**A build with [`MLP3DS_NO_TRAINING`](/mlp3ds/reference/#mlp3ds_no_training) leaves out all four functions on this page.** Calling one of them in that build fails to compile or link.

## `mlp_backward`

Computes the gradient of `loss` for every node up to and including `loss`.

```c
void mlp_backward(mlp_graph *g, int loss);
```

### Parameters

- `loss`: A 1x1 loss node, from `mlp_softmax_xent` or `mlp_mse`.

### Returns

Nothing. Read the gradients with `mlp_grad`, or pass them on with `mlp_adam` or `mlp_sgd`.

### Caveats

- Call `mlp_forward(g, loss)` first, with the same inputs and batch. `mlp_backward` uses the values the last forward left, and doesn't run forward itself.
- `loss` must be a 1x1 node that `mlp_forward` computes, such as a loss. A node that is not 1 by 1 fails the graph with `"backward needs a 1x1 loss node"`. An input or an `mlp_param` node fails the graph with `"backward needs a computed loss, not an input or param"`, even at 1 by 1.
- It clears the old gradients before it computes new ones, so you don't zero anything between steps.
- An id the graph doesn't have makes it do nothing. It records no error.

### Usage

#### Run training steps

This is the loop from [`examples/xor.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/xor.c). The inputs and labels are written once, before the loop.

```c
for (int step = 0; step < 500; step++) {
    mlp_forward(g, loss);
    mlp_backward(g, loss);
    mlp_adam(g, 0.05f);
}
```

## `mlp_adam`

Takes one training step with Adam. Adam keeps a running average of each weight's gradient and of its squared gradient. It moves each weight against the first average divided by the square root of the second.

```c
void mlp_adam(mlp_graph *g, float lr);
```

Each call updates every weight `w` from its gradient `grad` with these three lines. `t` counts the calls to `mlp_adam` on the graph, from 1.

```text
m = 0.9 * m + 0.1 * grad
v = 0.999 * v + 0.001 * grad * grad
w = w - lr * (m / (1 - 0.9^t)) / (sqrt(v / (1 - 0.999^t)) + 1e-8)
```

### Parameters

- `lr`: The learning rate, which scales each step. 0.001 is a usual rate. The XOR example uses 0.05, and the gesture example uses 0.01.

### Returns

Nothing.

### Caveats

- The two averages for each weight, and a count of the steps, live in the graph. `mlp_save`, `mlp_load`, and `mlp_copy_params` skip them, so a new graph that loads saved weights starts Adam from zero.
- The constants 0.9, 0.999, and 1e-8 in the update are fixed. You can't change them.

### Usage

#### Take one step after `mlp_backward`

Call it after `mlp_backward` in each training step, as [`examples/3ds-gesture/gesture.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-gesture/gesture.c) does.

```c
mlp_adam(g, 0.01f);
```

## `mlp_sgd`

Takes one training step with stochastic gradient descent and momentum. For each weight `w` with gradient `grad`, it sets `velocity = momentum * velocity - lr * grad`, then adds `velocity` to `w`.

```c
void mlp_sgd(mlp_graph *g, float lr, float momentum);
```

### Parameters

- `lr`: The learning rate, which scales each step.
- `momentum`: The share of the last step that carries into this one. 0 gives plain SGD.

### Returns

Nothing.

### Caveats

- `mlp_save`, `mlp_load`, and `mlp_copy_params` skip the velocity.

### Usage

#### Train with momentum

The library's tests train XOR for 2,000 steps with this call in place of `mlp_adam` in the [training loop](/mlp3ds/reference/training/#run-training-steps).

```c
mlp_sgd(g, 0.1f, 0.9f);
```

## `mlp_grad`

Returns a pointer to a node's gradients, laid out like its values.

```c
float *mlp_grad(mlp_graph *g, int node);
```

### Parameters

- `node`: The node to get the gradients of.

### Returns

A pointer to one float for each value of the node, in the same layout as `mlp_data`. It returns `NULL` for an input, and for an id the graph doesn't have.

### Caveats

- It holds the gradients from the last `mlp_backward`, and zeros before the first. A node with an id above the loss keeps its old gradients, because `mlp_backward` only clears nodes up to the loss.
- The pointer stays valid until `mlp_free`.
- `mlp_adam` and `mlp_sgd` read this buffer, so writing into it changes the next step.

### Usage

#### Check that the gradient reaches the first layer

Keep the id that `mlp_dense` returns. Its weights `W` are node `id - 3`.

```c
int dense1 = mlp_dense(g, x, 32);
int hidden = mlp_relu(g, dense1);
/* ... build the rest, then run one step ... */
mlp_forward(g, loss);
mlp_backward(g, loss);

int w = dense1 - 3;
const float *dw = mlp_grad(g, w);
float sum = 0.0f;
for (int i = 0; i < mlp_rows(g, w) * mlp_cols(g, w); i++)
    sum += dw[i] * dw[i];
printf("sum of squared gradients: %g\n", sum);
```
