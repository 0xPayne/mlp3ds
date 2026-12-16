---
title: "Speed and memory"
description: "How fast mlp3ds runs and how much memory it takes on a 3DS, and how to measure your own network."
---

Every time on this page was measured on an Old 3DS, the slowest 3DS. It has a 268 MHz ARM11 with no NEON, and mlp3ds runs on one of its cores. A game at 60 frames a second has 16.7 ms per frame, so each time below is a share of that budget.

## The numbers

| Network | Run one sample | Train on 16 samples | Memory to run | Memory to train |
|---|---|---|---|---|
| XOR 2-8-2 | 0.009 ms | 0.30 ms | 1.2 KB | 5.3 KB |
| Gestures 60-32-3 | 0.082 ms | 4.0 ms | 9.6 KB | 50 KB |
| Digits 784-128-10 | 5.2 ms | 152 ms | 403 KB | 1,692 KB |

Each column means one thing:

- **Run one sample** is one call to `mlp_forward` for one sample. This is inference.
- **Train on 16 samples** is one training step on a batch of 16: `mlp_forward`, `mlp_backward`, and `mlp_adam`.
- **Memory to run** is what a one-sample graph holds in a build without training.
- **Memory to train** is what a 16-sample graph holds in a build with training.

## What fits in a 16.7 ms frame

**XOR 2-8-2.** A run takes 0.009 ms and a training step takes 0.30 ms. Both fit in a frame many times over.

**Gestures 60-32-3.** A run takes 0.082 ms, half a percent of a frame. A training step takes 4.0 ms, a quarter of a frame. A training thread can run between frames without delaying one. The [gesture app](/mlp3ds/technical/examples/gesture/) trains this way, and its slowest frame stays at 16.7 ms.

**Digits 784-128-10.** A run takes 5.2 ms with the bench's inputs, and 1.23 ms for a real drawing. The next section explains the difference. A training step on 16 samples takes 152 ms, which is longer than nine frames. Training a network this size from scratch takes minutes, not frames. The digits app trains on the console at about 260 digits a second. It reaches 94.6% test accuracy after 1 epoch and 97.4% after 3, where an epoch is one pass over every training sample.

## Zeros make the matrix multiply faster

The bench fills its inputs with random numbers, so none of them is zero. Real inputs often have zeros, and the matrix multiply skips them. A zero input adds nothing to any sum, so the matrix multiply doesn't read that input's row of weights.

A drawn digit has about 150 nonzero pixels out of 784. The [digits app](/mlp3ds/technical/examples/digits/) runs one in 1.23 ms, against 5.2 ms in the table. The table's run times are the cost with no zeros. If your inputs are mostly zeros, your network runs faster than the table says.

The skip works during training too, in both `mlp_forward` and `mlp_backward`.

## Why training needs more memory

When you only run a network, each weight is one float. In a build with training, each weight also has a gradient and two running averages for Adam, so it takes four floats. Every node computed from the inputs gets a gradient too.

Build with `-DMLP3DS_NO_TRAINING` to leave all of that out. A one-sample digits network drops from 1,597 KB to 403 KB, about a quarter. A small network saves less. The XOR network drops from 1.8 KB to 1.2 KB. The library's code also shrinks, from 9.8 KB to 7.1 KB. [Leave out the training code](/mlp3ds/technical/inference-only/) shows the build flags.

## How the numbers were measured

[`tools/bench-3ds/main.c`](https://github.com/0xPayne/mlp3ds/blob/main/tools/bench-3ds/main.c) measured the times on the console:

- It builds each network like the examples: inputs, one hidden layer of ReLU units, and a softmax.
- It repeats each call until a round lasts at least 20 ms, and divides the round's time by the number of calls.
- Each time in the table is the median of 7 rounds.

Memory comes from `mlp_bytes`. Memory to run was measured on a PC, where `mlp_bytes` matches the 3DS within 0.3 KB. Memory to train is `mlp_bytes` of the 16-sample training graph.

The New 3DS has not been measured yet.

## Measure your own network

You can measure memory on your PC. This program prints the memory of a 60-32-3 network. Change the three numbers at the top to your own size:

```c
#include <stdio.h>
#include "mlp3ds.h"

#define INPUTS  60
#define HIDDEN  32
#define OUTPUTS 3

/* The KB a graph of this size holds, built like the networks in the table. */
static double kb(int rows, int train)
{
    mlp_graph *g = mlp_new(1);
    int x = mlp_input(g, rows, INPUTS);
    int logits = mlp_dense(g, mlp_relu(g, mlp_dense(g, x, HIDDEN)), OUTPUTS);
    mlp_softmax(g, logits);
    if (train)
        mlp_softmax_xent(g, logits, mlp_input(g, rows, OUTPUTS));
    double size = mlp_error(g) ? -1 : mlp_bytes(g) / 1024.0;
    mlp_free(g);
    return size;
}

int main(void)
{
#ifdef MLP3DS_NO_TRAINING
    printf("memory to run: %.1f KB\n", kb(1, 0));
#else
    printf("memory to train: %.1f KB\n", kb(16, 1));
#endif
    return 0;
}
```

Save it as `memory.c` in a clone of mlp3ds. Build and run it twice from the clone, once with training and once without:

```sh
cc -std=c99 -Iinclude memory.c src/*.c -lm -o memory && ./memory
cc -std=c99 -DMLP3DS_NO_TRAINING -Iinclude memory.c src/*.c -lm -o memory && ./memory
```

For the gesture size, it prints the two numbers from the table:

```
memory to train: 50.0 KB
memory to run: 9.6 KB
```

Times need the console. Add your size as a new line in the `nets` table at the top of `tools/bench-3ds/main.c`, such as `{ "mine", 100, 48, 5 },`. Then build the bench from the repository root. The script needs devkitPro, and it downloads the devkitPro 3DS template:

```sh
tools/check_3ds_template.sh tools/bench-3ds mlp3ds-bench
```

The script leaves `build/mlp3ds-bench.3dsx`. Run it from the Homebrew Launcher. It prints the median, fastest, and slowest time of a run and a training step for each network. Its memory numbers come from a build with training, so use the program above for memory to run.

## Next steps

See how the [gesture app](/mlp3ds/technical/examples/gesture/) fits training into its frame budget.
