---
title: "Training a network"
description: "How to train a network on your own data until it gives the right answers."
---

By the end of this page, you will have a program that trains a network on 1,024 samples, checks its answers on 256 test samples it never trained on, and saves the weights.

Your samples will come from your game, such as touch points or gyroscope readings. This page makes up its samples so the program runs on its own. Each sample is a random point in a square from -1 to 1, and the answer is the ring the point falls in:

| Answer | The point is |
|---|---|
| 0 | closer than 0.4 to the center |
| 1 | from 0.4 to 0.8 from the center |
| 2 | further than 0.8 from the center |

## Step 1: Put your samples in arrays

Keep each sample's floats in one row, and its answer as a number from 0 to 2:

```c
#define TRAIN   1024   /* samples to train on */
#define TEST    256    /* samples kept back to check the network */
#define BATCH   32     /* samples in each training step */
#define CLASSES 3      /* inner circle, middle ring, outside */

static float points[TRAIN + TEST][2];
static int rings[TRAIN + TEST];

/* A random float from -1 to 1, the same on every computer. */
static float coord(void)
{
    static unsigned state = 1;
    state = state * 1103515245u + 12345u;
    return (state >> 8) / 8388608.0f - 1.0f;
}

/* Makes up the samples: random points, each labeled with its ring. */
static void make_data(void)
{
    for (int i = 0; i < TRAIN + TEST; i++) {
        float px = coord(), py = coord();
        float r = sqrtf(px * px + py * py);
        points[i][0] = px;
        points[i][1] = py;
        rings[i] = r < 0.4f ? 0 : r < 0.8f ? 1 : 2;
    }
}
```

Every sample has the same number of floats, here 2. Keep the floats near 1 in size, as these are. [Feed it your own input](/mlp3ds/technical/your-own-input/) shows how to turn 3DS input into floats like these.

The first 1,024 samples are for training. The last 256 are test samples, kept back to check the network in Step 6. `coord` gives the same random numbers on every computer, so your output matches this page.

## Step 2: Build a network with room for one batch

A batch is the samples that one training step uses. Build the inputs with one row per sample in a batch, and the labels with one column per answer:

```c
mlp_graph *g = mlp_new(1);
int x = mlp_input(g, BATCH, 2);
int y = mlp_input(g, BATCH, CLASSES);
int hidden = mlp_relu(g, mlp_dense(g, x, 16));
int logits = mlp_dense(g, hidden, CLASSES);
int probs = mlp_softmax(g, logits);
int loss = mlp_softmax_xent(g, logits, y);
if (mlp_error(g)) {
    printf("%s\n", mlp_error(g));
    return 1;
}
```

A training step on a batch of 32 costs the same whether you have 1,024 samples or a million. The loss is the mean over the batch, so each step moves the weights to suit all 32 samples, not one.

## Step 3: Fill a batch

At the start of each training step, copy the next 32 samples into the input, and write their labels one-hot:

```c
/* Copy the next BATCH samples and their one-hot labels in. */
float *in = mlp_data(g, x), *label = mlp_data(g, y);
memset(label, 0, BATCH * CLASSES * sizeof(float));
for (int i = 0; i < BATCH; i++) {
    int s = (step * BATCH + i) % TRAIN;
    in[2 * i] = points[s][0];
    in[2 * i + 1] = points[s][1];
    label[CLASSES * i + rings[s]] = 1;
}
```

The `memset` sets every label float to 0. The loop then sets a 1 in each sample's row, in the column of its answer. `s` goes back to 0 after the last training sample, so training goes through the samples again and again.

## Step 4: Run a training step

After the batch is in place, run one training step:

```c
mlp_forward(g, loss);
mlp_backward(g, loss);
mlp_adam(g, 0.01f);
```

The `0.01f` is the learning rate. It sets how far each step moves the weights. The usual rate for Adam is 0.001, and [Your first network](/mlp3ds/get-started/first-network/) used 0.05.

Start at 0.001. If the loss falls too slowly, raise the rate. With 0.001, this program's loss is still 0.318 at step 2500, and it gets 239 of 256 test samples right. With 0.01, it gets 252 right. If the loss jumps up and down instead of falling, lower the rate.

## Step 5: Watch the loss fall

Every 500 steps, print the loss. The loss node holds one float, so read `mlp_data(g, loss)[0]`:

```c
if (step % 500 == 0)
    printf("step %4d  loss %.3f\n", step, mlp_data(g, loss)[0]);
```

Each print is the loss of one batch, so it can go up between two prints. Look at the trend over many prints.

## Step 6: Check the answers on test samples

A network can get its training samples right and still get new samples wrong. Run each test sample alone, and count the answers `mlp_argmax` gets right:

```c
mlp_set_batch(g, 1);
int correct = 0;
for (int s = TRAIN; s < TRAIN + TEST; s++) {
    memcpy(mlp_data(g, x), points[s], sizeof points[s]);
    mlp_forward(g, probs);
    correct += mlp_argmax(g, probs, 0) == rings[s];
}
printf("%d of %d test samples right\n", correct, TEST);
```

`mlp_set_batch(g, 1)` makes the whole graph use only the first row of every input, without building a new graph. To train again afterwards, call `mlp_set_batch(g, BATCH)` first.

## Step 7: Save the weights

Write the weights to a file:

```c
if (mlp_save(g, "rings.mlp3") != 0)
    printf("could not save rings.mlp3\n");
```

`mlp_save` returns 0 on success. Load the file with `mlp_load` into a network built the same way, as in [Running inference](/mlp3ds/get-started/running-inference/).

## Step 8: Compile and run it

Save the whole program below as `rings.c` in the root of the mlp3ds folder. Compile it with the library and run it:

```sh
cc -std=c99 -Iinclude rings.c src/*.c -lm -o rings
./rings
```

You see this:

```
step    0  loss 1.059
step  500  loss 0.214
step 1000  loss 0.099
step 1500  loss 0.047
step 2000  loss 0.035
step 2500  loss 0.100
252 of 256 test samples right
```

The loss falls from 1.059 to 0.035, then one batch at step 2500 gives 0.100. The network gets 252 of the 256 test samples right, and `rings.mlp3` now holds its weights.

## The whole program

```c
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "mlp3ds.h"

#define TRAIN   1024   /* samples to train on */
#define TEST    256    /* samples kept back to check the network */
#define BATCH   32     /* samples in each training step */
#define CLASSES 3      /* inner circle, middle ring, outside */

static float points[TRAIN + TEST][2];
static int rings[TRAIN + TEST];

/* A random float from -1 to 1, the same on every computer. */
static float coord(void)
{
    static unsigned state = 1;
    state = state * 1103515245u + 12345u;
    return (state >> 8) / 8388608.0f - 1.0f;
}

/* Makes up the samples: random points, each labeled with its ring. */
static void make_data(void)
{
    for (int i = 0; i < TRAIN + TEST; i++) {
        float px = coord(), py = coord();
        float r = sqrtf(px * px + py * py);
        points[i][0] = px;
        points[i][1] = py;
        rings[i] = r < 0.4f ? 0 : r < 0.8f ? 1 : 2;
    }
}

int main(void)
{
    make_data();

    mlp_graph *g = mlp_new(1);
    int x = mlp_input(g, BATCH, 2);
    int y = mlp_input(g, BATCH, CLASSES);
    int hidden = mlp_relu(g, mlp_dense(g, x, 16));
    int logits = mlp_dense(g, hidden, CLASSES);
    int probs = mlp_softmax(g, logits);
    int loss = mlp_softmax_xent(g, logits, y);
    if (mlp_error(g)) {
        printf("%s\n", mlp_error(g));
        return 1;
    }

    for (int step = 0; step < 3000; step++) {
        /* Copy the next BATCH samples and their one-hot labels in. */
        float *in = mlp_data(g, x), *label = mlp_data(g, y);
        memset(label, 0, BATCH * CLASSES * sizeof(float));
        for (int i = 0; i < BATCH; i++) {
            int s = (step * BATCH + i) % TRAIN;
            in[2 * i] = points[s][0];
            in[2 * i + 1] = points[s][1];
            label[CLASSES * i + rings[s]] = 1;
        }
        mlp_forward(g, loss);
        mlp_backward(g, loss);
        mlp_adam(g, 0.01f);
        if (step % 500 == 0)
            printf("step %4d  loss %.3f\n", step, mlp_data(g, loss)[0]);
    }

    /* Run each test sample alone and count the right answers. */
    mlp_set_batch(g, 1);
    int correct = 0;
    for (int s = TRAIN; s < TRAIN + TEST; s++) {
        memcpy(mlp_data(g, x), points[s], sizeof points[s]);
        mlp_forward(g, probs);
        correct += mlp_argmax(g, probs, 0) == rings[s];
    }
    printf("%d of %d test samples right\n", correct, TEST);

    if (mlp_save(g, "rings.mlp3") != 0)
        printf("could not save rings.mlp3\n");
    mlp_free(g);
    return 0;
}
```

## When the answer is a number

Some networks give a number instead of picking an answer, such as where a ball will land. For those, end the network at `mlp_dense` with no softmax, and train it with `mlp_mse`, the mean squared error:

```c
int pred = mlp_dense(g, hidden, 1);
int loss = mlp_mse(g, pred, target);
```

`target` is an input with the same shape as `pred`. Each row holds the numbers that sample should give. Read the answer from `mlp_data(g, pred)`. [`examples/3ds-paddle`](https://github.com/0xPayne/mlp3ds/tree/main/examples/3ds-paddle) predicts where a ball lands this way.

## Train inside a game, or on a PC

This page trains before it does anything else. To train while your game runs, see [Train while your game runs](/mlp3ds/technical/train-while-running/). To train with PyTorch and load the weights on the 3DS, see [Train on a PC](/mlp3ds/technical/train-on-pc/).

You can now train a network on your own samples, check it on samples it never saw, and save its weights.

## Next steps

[Feed it your own input](/mlp3ds/technical/your-own-input/) turns 3DS input, such as the gyroscope or the touchscreen, into samples.
