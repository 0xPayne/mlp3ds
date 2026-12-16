---
title: "Measure your network"
description: "How to measure the memory of any network size on your PC, and its run and training times on a 3DS."
---

At the end of this guide, you know how much memory your network takes, and how long it takes to run and train on a 3DS. [Speed and memory](/mlp3ds/technical/speed-and-memory/) has these numbers for three sizes. Use this guide when your size is not one of them.

## Step 1: Measure memory on your PC

`mlp_bytes` gives the same memory on a PC as on the 3DS, within 0.3 KB, so you don't need the console for this step. This program prints the memory of a 60-32-3 network. Change the three numbers at the top to your own size:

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

Save it as `memory.c` in a clone of mlp3ds. Build and run it twice from the clone, once with training and once without:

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

A 64-bit PC prints about 0.26 KB more than the 3DS would, because its pointers are twice as large. For the XOR size, 2-8-2, the program prints 5.6 KB to train, and the console reports 5.3 KB.

## Step 2: Measure time on the console

Times need the console. [`tools/bench-3ds/main.c`](https://github.com/0xPayne/mlp3ds/blob/main/tools/bench-3ds/main.c) is a 3DS program that times a run and a training step for each network in its `nets` table.

1. Add your size as a new line in the `nets` table at the top of `tools/bench-3ds/main.c`, such as `{ "mine", 100, 48, 5 },`.
2. Build the bench from the repository root. The script needs devkitPro, and it downloads the devkitPro 3DS template:

   ```sh
   tools/check_3ds_template.sh tools/bench-3ds mlp3ds-bench
   ```

3. Copy `build/mlp3ds-bench.3dsx` to `sdmc:/3ds/` and open it from the Homebrew Launcher.

For each network, the bench prints the median time of a run and of a training step on 16 samples. The fastest and slowest round follow in parentheses. It also prints memory, but from a build with training, so use step 1 for memory to run.

The bench fills its inputs with random numbers, none of them zero. If most of your inputs are zero, your network runs faster than the bench says. [Zeros make the matrix multiply faster](/mlp3ds/technical/speed-and-memory/#zeros-make-the-matrix-multiply-faster) explains why.

You now have the memory and the times of your own network size.

## Next steps

If your network doesn't fit your frame or your memory, read [Choosing a network size](/mlp3ds/technical/network-size/) to pick a smaller one.
