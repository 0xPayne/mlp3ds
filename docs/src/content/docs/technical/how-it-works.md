---
title: "How a graph works"
description: "How mlp3ds builds a graph of nodes, how training moves each weight, and why running and training never allocate memory."
---

A network in mlp3ds lives in a graph. You build the graph once, before your main loop starts. Then you run it every frame, or train it.

The code on this page uses the XOR network from [Your first network](/mlp3ds/get-started/first-network/). Read that page first if you haven't built a network yet.

## Each builder adds a node

Functions that add a node, such as `mlp_input`, `mlp_dense`, and `mlp_relu`, are builders. Each builder returns the new node's id, a plain `int`. A node is one step of the network's math, together with the floats that step produces.

These are the builder calls of the XOR network, with the ids they create:

```c
mlp_graph *g = mlp_new(42);
int x = mlp_input(g, 4, 2);                     /* node 0 */
int y = mlp_input(g, 4, 2);                     /* node 1 */
int hidden = mlp_relu(g, mlp_dense(g, x, 8));   /* nodes 2 to 6 */
int logits = mlp_dense(g, hidden, 2);           /* nodes 7 to 10 */
int probs = mlp_softmax(g, logits);             /* node 11 */
int loss = mlp_softmax_xent(g, logits, y);      /* node 12 */
```

The 42 is the seed for the random starting weights. [`mlp_new`](/mlp3ds/reference/graphs/#mlp_new) explains how the seed works.

`mlp_dense` adds a layer. A layer is a set of units that all read the same inputs. A unit computes one number. It multiplies each input by its own weight, adds the results, and adds a bias. `mlp_dense(g, x, 8)` adds a layer of 8 units, and each unit reads both floats of `x`.

`mlp_dense` builds its layer from four nodes, so seven builder calls make 13 nodes. This table lists every node:

| Id | Node | Added by | Rows x columns |
|---|---|---|---|
| 0 | `x`, the inputs | `mlp_input` | 4 x 2 |
| 1 | `y`, the labels, which are the right answers | `mlp_input` | 4 x 1 |
| 2 | weights, one row per input and one column per unit | `mlp_dense` | 2 x 8 |
| 3 | bias, one per unit | `mlp_dense` | 1 x 8 |
| 4 | matrix multiply of nodes 0 and 2 | `mlp_dense` | 4 x 8 |
| 5 | node 4 plus the bias | `mlp_dense` | 4 x 8 |
| 6 | `hidden`, ReLU of node 5 | `mlp_relu` | 4 x 8 |
| 7 | weights | `mlp_dense` | 8 x 2 |
| 8 | bias | `mlp_dense` | 1 x 2 |
| 9 | matrix multiply of nodes 6 and 7 | `mlp_dense` | 4 x 2 |
| 10 | `logits`, node 9 plus the bias | `mlp_dense` | 4 x 2 |
| 11 | `probs`, softmax of node 10 | `mlp_softmax` | 4 x 2 |
| 12 | `loss`, cross-entropy of nodes 10 and 1 | `mlp_softmax_xent` | 1 x 1 |

The table names the math with five words:

- A matrix multiply does the multiply and add of every unit, for every sample, in one step. Node 4 holds 8 sums for each of the 4 samples.
- ReLU keeps a positive number and turns a negative one into 0.
- Logits are the network's raw outputs, one per answer. The larger an answer's logit, the more the network favors that answer.
- Softmax turns the logits into probabilities, which are positive and add up to 1.
- Cross-entropy turns the logits and the labels into the loss. The loss is one number that is small when the network gives the right answer a probability near 1.

The weights and biases in nodes 2, 3, 7, and 8 are the numbers that training changes. This site calls all of them weights. Every other node is computed from them and from the inputs. `mlp_dense` returns the id of its last node, such as node 5. Its three parts, `mlp_param`, `mlp_matmul`, and `mlp_add_bias`, are public, so you can build a layer from them yourself.

## Build order is run order

A builder takes only ids that already exist, so a node can read only nodes built before it. Build order is therefore an order in which every node's inputs are ready. mlp3ds runs nodes in that order.

`mlp_forward(g, node)` runs nodes 0 to `node`, in id order, in one loop over an array. It doesn't sort the graph or schedule anything. For the XOR network:

- `mlp_forward(g, probs)` runs nodes 0 to 11. This is inference. Inputs go in, and probabilities come out of node 11.
- `mlp_forward(g, loss)` runs nodes 0 to 12. It fills `probs` on the way, because node 11 comes before node 12.

## Training moves each weight against its gradient

One training step is three calls:

```c
mlp_forward(g, loss);    /* nodes 0 to 12: how wrong is the network? */
mlp_backward(g, loss);   /* nodes 12 to 0: which way should each weight move? */
mlp_adam(g, 0.05f);      /* move every weight a little that way */
```

`mlp_forward` computes the loss. `mlp_backward` then computes a gradient for every weight. The gradient says how much the loss changes when that one weight changes. An optimizer is the function that uses the gradients to change the weights. mlp3ds has two optimizers, `mlp_adam` and `mlp_sgd`.

This program follows one weight of the XOR network through one training step. It is the first number of node 7, the weight between hidden unit 0 and output 0:

```c
#include <stdio.h>
#include <string.h>
#include "mlp3ds.h"

int main(void)
{
    mlp_graph *g = mlp_new(42);
    int x = mlp_input(g, 4, 2);
    int y = mlp_input(g, 4, 1);
    int hidden = mlp_relu(g, mlp_dense(g, x, 8));
    int logits = mlp_dense(g, hidden, 2);
    mlp_softmax(g, logits);
    int loss = mlp_softmax_xent(g, logits, y);
    if (mlp_error(g))
        return 1;
    const float in[]  = { 0, 0,  0, 1,  1, 0,  1, 1 };
    const float out[] = { 0, 1, 1, 0 };
    memcpy(mlp_data(g, x), in, sizeof in);
    memcpy(mlp_data(g, y), out, sizeof out);

    /* Node 7 is the second layer's weights. Its first number connects
     * hidden unit 0 to output 0. */
    float *weight = mlp_data(g, 7);
    float *gradient = mlp_grad(g, 7);

    mlp_forward(g, loss);
    mlp_backward(g, loss);
    float before = mlp_data(g, loss)[0];
    printf("loss %.4f, weight %.4f, gradient %.4f\n", before, weight[0], gradient[0]);

    weight[0] += 0.01f;   /* change the weight by hand */
    mlp_forward(g, loss);
    printf("weight + 0.01: the loss changes by %.5f, and 0.01 x gradient is %.5f\n",
           mlp_data(g, loss)[0] - before, 0.01f * gradient[0]);
    weight[0] -= 0.01f;   /* and put it back */

    mlp_adam(g, 0.05f);   /* move every weight against its gradient */
    mlp_forward(g, loss);
    printf("after mlp_adam: loss %.4f, weight %.4f\n", mlp_data(g, loss)[0], weight[0]);
    mlp_free(g);
    return 0;
}
```

It prints this:

```
loss 0.9479, weight -0.6473, gradient 0.1370
weight + 0.01: the loss changes by 0.00137, and 0.01 x gradient is 0.00137
after mlp_adam: loss 0.7775, weight -0.6973
```

The first line is the network before training. The weight is -0.6473, and its gradient is 0.1370.

The second line shows what the gradient means. Raising the weight by 0.01 raises the loss by 0.00137, which is 0.01 times the gradient. The gradient is positive, so a larger weight makes the network more wrong. A smaller weight makes it less wrong.

The third line is after `mlp_adam`. Adam moved the weight in the direction that lowers the loss, from -0.6473 down to -0.6973. It moved the other weights the same way, each against its own gradient, and the loss fell from 0.9479 to 0.7775. Adam sets the size of each move from the learning rate. On the first step, every weight with a nonzero gradient moves by 0.05, whatever the size of its gradient.

A weight with a gradient of 0 stays where it is. In this run, 9 of the 42 weights have a gradient of 0. Five of them belong to hidden unit 5, which gives 0 for all four samples, so a small change to them doesn't change the loss. The other four each connect an input to a hidden unit that is above 0 for only one sample, and that sample has a 0 on that input.

`mlp_backward` finds every gradient in one pass, without trying each weight by hand. It walks the nodes in reverse, from node 12 down to node 0. For each node, it uses the gradients of that node's floats to compute the gradients of the nodes it reads. So `mlp_backward` computes node 10's gradients from node 12's, node 9's from node 10's, and node 7's from node 9's. `mlp_backward` clears the old gradients before it starts, so you have nothing to reset between training steps. The loss node must have one row and one column. If it doesn't, `mlp_backward` stores the error "backward needs a 1x1 loss node" in the graph and computes no gradients.

`examples/xor.c` takes 500 of these steps, and the loss falls below 0.001.

## One sample per row

Every node is a matrix of floats with one sample per row. In the XOR network, input `x` is 4 x 2, four samples of two floats each. Every node computed from `x` also has 4 rows. The weights don't, because every sample uses the same weights. The loss doesn't either, because it averages all the rows into one number.

The row count you give `mlp_input` is a maximum. `mlp_set_batch(g, n)` makes every input use only its first `n` rows, and every node computed from an input follows. It changes no memory. It only changes how many rows the next `mlp_forward` and `mlp_backward` compute.

The [digits app](/mlp3ds/technical/examples/digits/) uses this. It builds one graph with 32 rows and trains it on 32 digits at a time. Before it reads one drawing, it calls `mlp_set_batch(g, 1)`. The [gesture app](/mlp3ds/technical/examples/gesture/) builds two graphs instead, one with 16 rows and one with 1 row. Its training thread and its main loop use them at the same time, so they can't share one graph.

## Running and training never allocate

Each builder allocates the floats for its node. In a build with training, it also allocates space for gradients and for Adam. [Why training needs more memory](/mlp3ds/technical/speed-and-memory/#why-training-needs-more-memory) counts that space.

After the build, `mlp_forward`, `mlp_backward`, `mlp_adam`, and `mlp_sgd` never allocate. A graph that builds can train and run for as long as your program runs, without running out of memory.

A game has no good way to handle `malloc` failing halfway through a frame. With mlp3ds, the calls you make every frame can't fail that way. Memory for the network runs out during the build, before your main loop starts, where your program can show a message and quit. The gesture app shows "Could not build the networks." and waits for START.

`mlp_save` and `mlp_load` are the exception. Each allocates a buffer the size of the weight file, and returns -1 if it can't.

`mlp_bytes(g)` returns how much memory the graph holds. [Speed and memory](/mlp3ds/technical/speed-and-memory/) lists it for three network sizes.

## The first error stays in the graph

A builder that fails, for example on shapes that don't match, doesn't stop your program. It stores an error message in the graph and returns -1. Every later builder then returns -1, and `mlp_forward`, `mlp_backward`, and the optimizers do nothing. Later failures don't replace the message.

The message is a fixed string that says what went wrong in the first call that failed. An example is "softmax_xent: labels need 1 column and the same rows as logits". The message doesn't give the line. Because the first message stays, you can check once. Call `mlp_error` after the last builder, instead of after every line. `mlp_new` follows the same rule. If it can't allocate, it returns a graph that has already failed with "out of memory", so the same check catches that too. [Your first network](/mlp3ds/get-started/first-network/) shows the check.

## Recap

- A builder adds a node to the graph and returns its id.
- `mlp_forward(g, node)` runs nodes 0 to `node`, in the order you built them.
- A training step is `mlp_forward`, `mlp_backward`, and an optimizer. Each weight moves against its gradient.
- Every node holds one sample per row, and `mlp_set_batch` sets how many rows run.
- After the build, running and training never allocate, so they can't run out of memory.
- A failed builder leaves its message in the graph. Check `mlp_error` once, after the last builder.

## Next steps

Read [Choosing a network size](/mlp3ds/technical/network-size/) to decide how many hidden units your own network needs.
