---
title: "Measure your network"
description: "How to measure the memory of any network size on your PC, and its run and training times on a 3DS."
---

At the end of this guide, you know how much memory your network takes. You also know how long it takes to run and train on a 3DS. [Speed and memory](/mlp3ds/technical/speed-and-memory/) has these numbers for three sizes. Use this guide when your size is not one of them.

## Step 1: Measure memory on your PC

`mlp_bytes` gives the same memory on a PC as on the 3DS, within 0.3 KB, so you don't need the console for this step. This program prints the memory of a 60-32-3 network. Change the three numbers at the top to your own size.

```c
#include <stdio.h>
#include "mlp3ds.h"

#define INPUTS  60
#define HIDDEN  32
#define OUTPUTS 3

/* The KB a graph of this size holds, built like the example networks. */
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

For a second hidden layer, add `#define HIDDEN2 16` under the other defines, with your own size. Then replace the `int logits` line in `kb` with these three lines:

```c
int h1 = mlp_relu(g, mlp_dense(g, x, HIDDEN));
int h2 = mlp_relu(g, mlp_dense(g, h1, HIDDEN2));
int logits = mlp_dense(g, h2, OUTPUTS);
```

Save the program as `memory.c` in a clone of mlp3ds. Build and run it twice from the clone, once with training and once without:

```sh
cc -std=c99 -Iinclude memory.c src/*.c -lm -o memory && ./memory
cc -std=c99 -DMLP3DS_NO_TRAINING -Iinclude memory.c src/*.c -lm -o memory && ./memory
```

For the gesture size, it prints the two numbers from the table in [Speed and memory](/mlp3ds/technical/speed-and-memory/):

```
memory to train: 50.0 KB
memory to run: 9.6 KB
```

The first number is a graph of 16 samples in a build with training. The second is a graph of 1 sample in a build without training, for a program that only runs the network.

## Step 2: Measure time on the console

Times need the console. [`tools/bench-3ds/main.c`](https://github.com/0xPayne/mlp3ds/blob/main/tools/bench-3ds/main.c) is a 3DS program that times a run and a training step for each network in its `nets` table.

1. Add your size as a new line in the `nets` table at the top of `tools/bench-3ds/main.c`, such as `{ "mine", 100, 48, 5 },`.
2. Build the bench from the repository root. The script needs devkitPro, and it downloads the devkitPro 3DS template:

   ```sh
   tools/check_3ds_template.sh tools/bench-3ds mlp3ds-bench
   ```

3. Copy `build/mlp3ds-bench.3dsx` to `sdmc:/3ds/` and open it from the Homebrew Launcher.

For each network, the bench prints its name and size, then three lines. On an Old 3DS, the gesture lines look like this, with words in place of the numbers your run fills in:

```
gesture 60-32-3
  read        0.082 ms (fastest-slowest)
  step x16    4.0 ms (fastest-slowest)
  loss first -> last, memory 34.0 KB read, 50.0 KB train
```

- `read` is one run of the network on one sample. `step x16` is one training step on 16 samples. Each time is the median of 7 rounds, and the fastest and slowest round follow in parentheses. The bench prints each time to 4 decimals.
- `loss` gives the loss before and after the bench's training steps.
- The bench builds with training, so `KB read` includes the memory that training needs. For the gesture network, that is 34.0 KB, where step 1 gives 9.6 KB to run. Use step 1 for the memory to run.

The memory figures above come from the bench built on a PC. A PC gives the same memory as the 3DS, within 0.3 KB.

The bench fills its inputs with random numbers, none of them zero. If most of your inputs are zero, your network runs faster than the bench says. [Zeros make the matrix multiply faster](/mlp3ds/technical/speed-and-memory/#zeros-make-the-matrix-multiply-faster) explains why.

You now have the memory and the times of your own network size.

## Next steps

If your network doesn't fit your frame or your memory, read [Choosing a network size](/mlp3ds/technical/network-size/) to pick a smaller one.
