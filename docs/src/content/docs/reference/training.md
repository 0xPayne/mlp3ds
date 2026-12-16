---
title: "Training"
description: "The functions that compute gradients and update the weights."
---

Training changes a network's weights so its loss gets smaller. One training step is three calls: [`mlp_forward`](/mlp3ds/reference/running/#mlp_forward) on the loss, `mlp_backward`, and an optimizer step, `mlp_adam` or `mlp_sgd`. `mlp_backward` computes the gradients, which say for each weight how much the loss grows when that weight grows. The optimizer moves each weight the other way.

**A build with `-DMLP3DS_NO_TRAINING` leaves out all four functions on this page.** A call to one of them then fails to build. See [Building without training](/mlp3ds/reference/#building-without-training).

## `mlp_backward`

Computes the gradient of `loss` for every node up to and including `loss`.

```c
void mlp_backward(mlp_graph *g, int loss);
```

### Parameters

- `g`: The graph to compute gradients in.
- `loss`: A 1x1 loss node, from `mlp_softmax_xent` or `mlp_mse`.

### Returns

Nothing. Read the gradients with `mlp_grad`, or pass them on with `mlp_adam` or `mlp_sgd`.

### Caveats

- Call `mlp_forward(g, loss)` first, with the same inputs and batch. `mlp_backward` uses the values the last forward left, and doesn't run forward itself.
- `loss` must be built 1 by 1. Otherwise the graph fails with `"backward needs a 1x1 loss node"`, and every later call does nothing.
- It clears the old gradients before it computes new ones, so you don't zero anything between steps.
- An id the graph doesn't have makes it do nothing and records no error. It also does nothing on a failed graph.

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

Takes one training step with Adam, an optimizer that adapts the step size of each weight.

```c
void mlp_adam(mlp_graph *g, float lr);
```

### Parameters

- `g`: The graph to train.
- `lr`: The learning rate, which scales each step. 0.001 is a usual rate. The XOR example uses 0.05, and the gesture example uses 0.01.

### Returns

Nothing.

### Caveats

- Call `mlp_backward` first. `mlp_adam` uses the gradients the last backward left, so a second call without a new backward applies the same gradients again.
- It changes every `mlp_param` node in the graph, including any the loss doesn't read.
- Adam keeps two numbers for each weight and a count of its steps, all in the graph. `mlp_save`, `mlp_load`, and `mlp_copy_params` don't save, load, or copy them. A new graph that loads saved weights starts Adam from zero.
- `mlp_adam` and `mlp_sgd` share one state buffer for each weight. Use one optimizer for each graph. If you switch, the first steps of the new optimizer use the old one's state.
- It does nothing on a failed graph.
- β1 is 0.9, β2 is 0.999, and ε is 1e-8. You can't change them.

### Usage

#### Take one step and read the loss

[`examples/3ds-gesture/gesture.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-gesture/gesture.c) trains its network with these three calls.

```c
mlp_forward(g, loss);
mlp_backward(g, loss);
mlp_adam(g, 0.01f);
float now = mlp_data(g, loss)[0];   /* the loss before this step */
```

## `mlp_sgd`

Takes one training step with stochastic gradient descent and momentum.

```c
void mlp_sgd(mlp_graph *g, float lr, float momentum);
```

### Parameters

- `g`: The graph to train.
- `lr`: The learning rate, which scales each step.
- `momentum`: The share of the last step that carries into this one. 0 gives plain SGD.

### Returns

Nothing. For each weight, `mlp_sgd` sets `velocity = momentum * velocity - lr * gradient`, then adds `velocity` to the weight.

### Caveats

- Call `mlp_backward` first. `mlp_sgd` uses the gradients the last backward left.
- It changes every `mlp_param` node in the graph, including any the loss doesn't read.
- `mlp_sgd` and `mlp_adam` share one state buffer for each weight. Use one optimizer for each graph.
- The velocity is not saved, loaded, or copied with the weights.
- It does nothing on a failed graph.

### Usage

#### Train with momentum

The library's tests train XOR this way for 2,000 steps.

```c
for (int step = 0; step < 2000; step++) {
    mlp_forward(g, loss);
    mlp_backward(g, loss);
    mlp_sgd(g, 0.1f, 0.9f);
}
```

## `mlp_grad`

Returns a pointer to a node's gradients, laid out like its values.

```c
float *mlp_grad(mlp_graph *g, int node);
```

### Parameters

- `g`: The graph that holds the node.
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
