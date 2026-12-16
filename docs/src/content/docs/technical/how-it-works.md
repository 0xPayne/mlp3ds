---
title: "How a graph works"
description: "How mlp3ds builds, runs and trains a graph of nodes, and why it never allocates after building."
---

A network in mlp3ds lives in a graph. You build the graph once, before your main loop starts. Then you run it every frame, or train it, as many times as you like. This page explains what a graph holds, the order it runs in, and why each design choice suits a 3DS program.

The page uses the XOR network from [Your first network](/mlp3ds/get-started/first-network/). Read that page first if you haven't built a network yet.

## Each builder adds a node

You build a network with calls such as `mlp_input`, `mlp_dense`, and `mlp_relu`, called builders. Each builder adds a node to the graph and returns the node's id, a plain `int`. A node is one step of the network's math, together with the floats that step produces.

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

Seven builder calls make 13 nodes, because each `mlp_dense` adds four. This table lists every node:

| Id | Node | Added by | Rows x columns |
|---|---|---|---|
| 0 | `x`, the inputs | `mlp_input` | 4 x 2 |
| 1 | `y`, the labels | `mlp_input` | 4 x 2 |
| 2 | weights | `mlp_dense` | 2 x 8 |
| 3 | bias | `mlp_dense` | 1 x 8 |
| 4 | matrix multiply of nodes 0 and 2 | `mlp_dense` | 4 x 8 |
| 5 | node 4 plus the bias | `mlp_dense` | 4 x 8 |
| 6 | `hidden`, ReLU of node 5 | `mlp_relu` | 4 x 8 |
| 7 | weights | `mlp_dense` | 8 x 2 |
| 8 | bias | `mlp_dense` | 1 x 2 |
| 9 | matrix multiply of nodes 6 and 7 | `mlp_dense` | 4 x 2 |
| 10 | `logits`, node 9 plus the bias | `mlp_dense` | 4 x 2 |
| 11 | `probs`, softmax of node 10 | `mlp_softmax` | 4 x 2 |
| 12 | `loss`, cross-entropy of nodes 10 and 1 | `mlp_softmax_xent` | 1 x 1 |

## `mlp_dense` is four nodes

A dense layer computes `x W + b`. Each of its outputs is a weighted sum of every input, plus a bias. `mlp_dense` builds that sum from four nodes, which are nodes 2 to 5 in the table:

1. `mlp_param` adds the weights `W`, one row per input and one column per unit.
2. `mlp_param` adds the bias `b`, one row with one column per unit.
3. `mlp_matmul` adds `x W`.
4. `mlp_add_bias` adds `x W + b`. `mlp_dense` returns this node's id.

The weights and the bias are the numbers that training changes. Every other node is computed from them and from the inputs. `mlp_param`, `mlp_matmul`, and `mlp_add_bias` are public, so you can build a layer from them yourself.

## Build order is run order

A builder takes only ids that already exist, so a node can read only nodes built before it. Build order is therefore an order in which every node's inputs are ready. mlp3ds runs nodes in that order.

`mlp_forward(g, node)` runs nodes 0 to `node`, in id order, in one loop over an array. It doesn't sort the graph or schedule anything. For the XOR network:

- `mlp_forward(g, probs)` runs nodes 0 to 11. This is inference: inputs go in, and probabilities come out of node 11.
- `mlp_forward(g, loss)` runs nodes 0 to 12. It fills `probs` on the way, because node 11 comes before node 12.

You can read the run order from your own code, top to bottom. If a node runs, its builder call is in your code above the node you passed to `mlp_forward`.

## Forward and backward

Training changes the weights so that the network's answers move closer to the labels. One training step is three calls:

```c
mlp_forward(g, loss);    /* nodes 0 to 12: how wrong is the network? */
mlp_backward(g, loss);   /* nodes 12 to 0: which way should each weight move? */
mlp_adam(g, 0.05f);      /* move every weight a little that way */
```

`mlp_forward` computes the loss, one number that is larger when the answers are further from the labels. `mlp_backward` walks the same nodes in reverse, from node 12 down to node 0. At each node it computes the gradient, which says how the loss changes when each of that node's floats changes. `mlp_adam` then moves every weight against its gradient, so the loss goes down. `mlp_sgd` is the other optimizer, and it does the same job with a simpler rule.

`mlp_backward` needs a loss node with one row and one column. It clears the old gradients before it starts, so you have nothing to reset between training steps.

## One sample per row

Every node is a matrix of floats with one sample per row. In the XOR network, input `x` is 4 x 2: four samples of two floats each. Every node computed from `x` also has 4 rows. The weights and the bias don't, because every sample uses the same weights. The loss doesn't either, because it averages all the rows into one number.

The row count you give `mlp_input` is a maximum. `mlp_set_batch(g, n)` makes every input use only its first `n` rows, and every node computed from an input follows. It changes no memory. It only changes how many rows the next `mlp_forward` and `mlp_backward` compute.

The [digits app](/mlp3ds/technical/examples/digits/) uses this. It builds one graph with 32 rows and trains it on 32 digits at a time. Before it reads one drawing, it calls `mlp_set_batch(g, 1)`. The [gesture app](/mlp3ds/technical/examples/gesture/) builds two graphs instead, one with 16 rows and one with 1 row. Its training thread and its main loop use them at the same time, so they can't share one graph.

## All memory is allocated while you build

Each builder allocates the floats for its node. In a build with training, each node also gets space for its gradients, and each weight gets space for Adam's two running averages. `mlp_forward`, `mlp_backward`, `mlp_adam`, and `mlp_sgd` never allocate.

So **a graph that builds can train and run for as long as your program runs, without running out of memory.** A game has no good way to handle `malloc` failing halfway through a frame. With mlp3ds, memory can only run out during the build, before your main loop starts. At that point your program can show a message and quit. The gesture app shows "Could not build the networks." and waits for START.

`mlp_bytes(g)` returns how much memory the graph holds. [Speed and memory](/mlp3ds/technical/speed-and-memory/) lists it for three network sizes.

## The first error sticks

A call can fail, for example on shapes that don't match or when no memory is left. The graph then stores an error message. Every later builder returns -1, and `mlp_forward`, `mlp_backward`, and the optimizers do nothing. Later failures don't replace the message, so it describes the first call that failed.

This program gives the labels three columns, but the network has only two outputs:

```c
#include <stdio.h>
#include "mlp3ds.h"

int main(void)
{
    mlp_graph *g = mlp_new(1);
    int x = mlp_input(g, 1, 2);
    int y = mlp_input(g, 1, 3);                 /* labels for 3 answers */
    int logits = mlp_dense(g, x, 2);            /* but only 2 outputs */
    int loss = mlp_softmax_xent(g, logits, y);  /* fails here */
    int probs = mlp_softmax(g, logits);         /* does nothing */
    printf("loss %d, probs %d\n", loss, probs);
    if (mlp_error(g))
        printf("%s\n", mlp_error(g));
    mlp_free(g);
    return 0;
}
```

It prints this:

```
loss -1, probs -1
softmax_xent: logits and labels differ in shape
```

Because of this rule, you check `mlp_error` once, after the last builder, instead of after every call. `mlp_new` follows the same rule. It never returns `NULL`. If it can't allocate, it returns a graph that has already failed with "out of memory", and your one check catches that too.

Do the check before you write any inputs. `mlp_data` returns `NULL` for the id -1, so a program that skips the check and writes through `mlp_data` crashes.

## The same seed gives the same weights

Training starts from random weights. `mlp_dense` draws them from a xorshift generator, seeded by the number you pass to `mlp_new`. Xorshift uses only integer shifts and XORs, so every platform draws the same weights from the same seed. A network built on your PC with seed 42 starts with the same weights as one built on the 3DS with seed 42.

The seed is a choice between runs that repeat and runs that differ. `make test` builds every test network with a fixed seed, so a test gives the same result on every run. The [paddle app](/mlp3ds/technical/examples/paddle/) seeds its network from the system clock, so each time you press Y the CPU starts from a different network.

## Next steps

Read [Choosing a network size](/mlp3ds/technical/network-size/) to decide how many hidden units your own network needs.
