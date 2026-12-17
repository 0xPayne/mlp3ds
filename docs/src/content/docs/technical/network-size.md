---
title: "Choosing a network size"
description: "How to pick the number of hidden units for your task, and how to tell from two accuracy numbers whether you need more units or more samples."
---

A one-hidden-layer network's size is three numbers: the floats that go in, the hidden units in the middle, and the numbers that come out. This site writes them as inputs-hidden-outputs, so the gesture network is 60-32-3. Your input decides the first number and your task decides the last. You choose the middle one.

A hidden unit is one unit of the layer between the inputs and the outputs. It multiplies each input by its own weight, adds them up with a bias, and passes the sum through ReLU. ReLU keeps a positive number and turns a negative one into 0. Each hidden unit gives one number, and the output layer reads all of them.

## Every network in the repository

Each example has one hidden layer of ReLU units:

| Network | Size | What it does |
|---|---|---|
| XOR | 2-8-2 | Gives XOR of two inputs |
| Gestures | 60-32-3 | Picks one of 3 gestures from the gyroscope |
| Paddle | 2-64-1 | Gives one number, the height where the ball will arrive |
| Digits | 784-128-10 | Picks one of 10 digits from a drawing |

## One output per answer

If the network picks an answer, give it one output per answer. The gesture network has 3 outputs for 3 gestures, and the digits network has 10 outputs for 10 digits. `mlp_softmax` turns the outputs into probabilities, and `mlp_softmax_xent` is the loss that training lowers.

If the network gives numbers, give it one output per number. The paddle network gives one height, so it has one output, and `mlp_mse` is its loss.

Choose the answers before you ship. A weight file loads only into a graph built the same way. If you add an answer later, the player's saved weights no longer load.

## The input count is a choice too

The number of inputs comes from how you turn your input into floats. The gesture app records up to 120 frames of three gyroscope axes. It resamples each recording to 20 steps before the network sees it, so the network takes 60 floats instead of up to 360. [Turn 3DS input into floats](/mlp3ds/technical/your-own-input/) shows how to turn 3DS input into floats.

## Sizes that worked in the examples

One hidden layer was enough for every example in the repository. 32 hidden units were enough for 3 gestures, and 128 for 10 digits. Start with one hidden layer, sized near the example closest to your task.

A second hidden layer is one more line. No example needs one, but the API allows it:

```c
int h1 = mlp_relu(g, mlp_dense(g, x, 128));
int h2 = mlp_relu(g, mlp_dense(g, h1, 64));
int logits = mlp_dense(g, h2, 10);
```

## Keep some samples back for checking

A network can answer every sample it trained on and still fail on new ones. So keep some samples out of training, and measure the network on them. Accuracy is the share of samples the network answers right. The repository checks its networks this way:

- `make test` trains the gesture network on five made-up recordings of each gesture. It then checks the network on 120 new recordings. 60 are taught gestures, and the test counts how many the network names right. 60 are motions it was never taught, and the test counts how many it turns down. [The gesture app's test](/mlp3ds/technical/examples/gesture/#build-and-test) gives the pass mark and the output.
- The digits app measures accuracy on 1,000 MNIST digits that it never trains on. [Speed and memory](/mlp3ds/technical/speed-and-memory/#what-fits-in-a-167-ms-frame) gives the accuracy it reaches on the console.

A player who teaches five samples per gesture has none to spare for checking. In that case, record your own samples during development and keep them out of training. Check each change to the network on them, as the gesture test checks on recordings that never reach training.

## Two accuracy numbers tell you what to change

Measure accuracy on the samples the network trained on, and on the samples you kept back. Then find your row:

| Trained samples | Unseen samples | What to change |
|---|---|---|
| Low accuracy | Low accuracy | Train for more steps, change the learning rate, or add hidden units |
| High accuracy | Low accuracy | Add samples |
| High accuracy | High accuracy | Nothing. The size works |

This run shows these problems on the digits network. Each line trains a 784-hidden-10 network with batches of 32 samples. Then it measures accuracy on its training samples, and on 10,000 MNIST test digits it never trained on. The first five lines take 5,000 training steps at a learning rate of 0.001:

| Training samples | Hidden units | Accuracy on trained samples | Accuracy on unseen samples |
|---|---|---|---|
| 60,000 | 2 | 63.6% | 63.1% |
| 60,000 | 8 | 91.6% | 91.3% |
| 60,000 | 128 | 98.2% | 97.3% |
| 300 | 128 | 100.0% | 80.7% |
| 300 | 8 | 100.0% | 76.7% |

With 2 hidden units, the network gets more than a third of its own training digits wrong. It gets about as many new ones wrong. Two numbers are too few to tell 10 digits apart. Adding units raised both accuracies, up to 98.2% and 97.3% with 128 units.

With 300 training samples, the network gets every one of them right. It still gets about one new digit in five wrong. It learned those 300 drawings rather than what the digits have in common. Training on all 60,000 samples raised its unseen accuracy from 80.7% to 97.3%. Fewer hidden units did not help. With 8 units, unseen accuracy fell to 76.7%.

Low accuracy on both can also mean that training stopped too early, or that the learning rate is wrong for the network. The last two lines train the 128-unit network on all 60,000 samples, as in the third line, but change one setting:

| Change | Accuracy on trained samples | Accuracy on unseen samples |
|---|---|---|
| 5,000 steps at rate 0.001, as above | 98.2% | 97.3% |
| 500 steps instead of 5,000 | 92.8% | 92.8% |
| Learning rate 0.1 instead of 0.001 | 52.6% | 53.0% |

So before you add units, try more training steps and the learning rate of the closest example. The examples use 0.001 for digits, 0.01 for gestures, 0.02 for the paddle, and 0.05 for XOR.

If you can't record more samples, make more from the ones you have. At each training step, the gesture app trims up to a tenth off either end of a recording. So the network sees each gesture started early or late. The paddle app adds the mirror image of each rally.

<details>
<summary>The program behind these tables</summary>

Save this as `sizes.c` in a clone of mlp3ds. Run `./tools/fetch_mnist.sh` first to put MNIST in `data/`.

```c
#include <stdio.h>
#include <string.h>
#include "mlp3ds.h"

#define BATCH 32
#define TEST  60000   /* the 10,000 test digits come after the 60,000 training digits */

static unsigned char pixels[70000][784], digit[70000];

static int load(const char *images, const char *labels, int first, int count)
{
    FILE *fi = fopen(images, "rb"), *fl = fopen(labels, "rb");
    int ok = fi && fl && fseek(fi, 16, SEEK_SET) == 0 && fseek(fl, 8, SEEK_SET) == 0
          && fread(pixels[first], 784, count, fi) == (size_t)count
          && fread(digit + first, 1, count, fl) == (size_t)count;
    if (fi)
        fclose(fi);
    if (fl)
        fclose(fl);
    return ok;
}

/* A random number, the same on every computer. */
static unsigned next(void)
{
    static unsigned state = 1;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

/* Copies the digits in pick into the inputs and labels. */
static void fill(mlp_graph *g, int x, int y, const int *pick, int n)
{
    mlp_set_batch(g, n);
    memset(mlp_data(g, y), 0, n * 10 * sizeof(float));
    for (int i = 0; i < n; i++) {
        for (int p = 0; p < 784; p++)
            mlp_data(g, x)[i * 784 + p] = pixels[pick[i]][p] / 255.0f;
        mlp_data(g, y)[i * 10 + digit[pick[i]]] = 1;
    }
}

/* The percentage of count digits, from first on, that the network gets right. */
static float accuracy(mlp_graph *g, int x, int y, int probs, int first, int count)
{
    int pick[BATCH], right = 0;
    for (int start = 0; start < count; start += BATCH) {
        int n = count - start < BATCH ? count - start : BATCH;
        for (int i = 0; i < n; i++)
            pick[i] = first + start + i;
        fill(g, x, y, pick, n);
        mlp_forward(g, probs);
        for (int i = 0; i < n; i++)
            right += mlp_argmax(g, probs, i) == digit[pick[i]];
    }
    return 100.0f * right / count;
}

/* Trains a 784-hidden-10 network on the first `samples` training digits. */
static void run(int samples, int hidden, int steps, float rate)
{
    mlp_graph *g = mlp_new(1);
    int x = mlp_input(g, BATCH, 784);
    int y = mlp_input(g, BATCH, 10);
    int logits = mlp_dense(g, mlp_relu(g, mlp_dense(g, x, hidden)), 10);
    int probs = mlp_softmax(g, logits);
    int loss = mlp_softmax_xent(g, logits, y);
    if (mlp_error(g)) {
        printf("%s\n", mlp_error(g));
        return;
    }
    int pick[BATCH];
    for (int step = 0; step < steps; step++) {
        for (int i = 0; i < BATCH; i++)
            pick[i] = next() % samples;
        fill(g, x, y, pick, BATCH);
        mlp_forward(g, loss);
        mlp_backward(g, loss);
        mlp_adam(g, rate);
    }
    printf("%5d samples, %3d hidden units, %4d steps at %.3f: training %5.1f%%, unseen %5.1f%%\n",
           samples, hidden, steps, rate,
           accuracy(g, x, y, probs, 0, samples), accuracy(g, x, y, probs, TEST, 10000));
    mlp_free(g);
}

int main(void)
{
    if (!load("data/train-images-idx3-ubyte", "data/train-labels-idx1-ubyte", 0, 60000)
            || !load("data/t10k-images-idx3-ubyte", "data/t10k-labels-idx1-ubyte", TEST, 10000)) {
        printf("No MNIST in data/. Run tools/fetch_mnist.sh first.\n");
        return 1;
    }
    run(60000, 2, 5000, 0.001f);
    run(60000, 8, 5000, 0.001f);
    run(60000, 128, 5000, 0.001f);
    run(300, 128, 5000, 0.001f);
    run(300, 8, 5000, 0.001f);
    run(60000, 128, 500, 0.001f);
    run(60000, 128, 5000, 0.1f);
    return 0;
}
```

Build and run it from the clone:

```sh
cc -std=c99 -O2 -Iinclude sizes.c src/*.c -lm -o sizes && ./sizes
```

It prints this:

```
60000 samples,   2 hidden units, 5000 steps at 0.001: training  63.6%, unseen  63.1%
60000 samples,   8 hidden units, 5000 steps at 0.001: training  91.6%, unseen  91.3%
60000 samples, 128 hidden units, 5000 steps at 0.001: training  98.2%, unseen  97.3%
  300 samples, 128 hidden units, 5000 steps at 0.001: training 100.0%, unseen  80.7%
  300 samples,   8 hidden units, 5000 steps at 0.001: training 100.0%, unseen  76.7%
60000 samples, 128 hidden units,  500 steps at 0.001: training  92.8%, unseen  92.8%
60000 samples, 128 hidden units, 5000 steps at 0.100: training  52.6%, unseen  53.0%
```

</details>

## What each size costs

Each `mlp_dense` layer holds one weight for every pair of input and unit, plus one bias per unit. Count the weights of a one-hidden-layer network like this:

```
inputs x hidden + hidden + hidden x outputs + outputs
```

| Network | Weights |
|---|---|
| XOR 2-8-2 | 2 x 8 + 8 + 8 x 2 + 2 = 42 |
| Paddle 2-64-1 | 2 x 64 + 64 + 64 x 1 + 1 = 257 |
| Gestures 60-32-3 | 60 x 32 + 32 + 32 x 3 + 3 = 2,051 |
| Digits 784-128-10 | 784 x 128 + 128 + 128 x 10 + 10 = 101,770 |

The weight count sets both costs. Running one sample does about one multiply-add per weight. Each weight is a 4-byte float, and a build with training needs more. [Why training needs more memory](/mlp3ds/technical/speed-and-memory/#why-training-needs-more-memory) counts it. [Speed and memory](/mlp3ds/technical/speed-and-memory/) has the measured time and memory of the XOR, gesture, and digits networks. [Measure your network](/mlp3ds/technical/measure/) shows how to measure your own size.

When a network has many inputs, most of its weights are in the first layer. In the digits network, 784 x 128 = 100,352 of the 101,770 weights connect the pixels to the hidden units. So fewer inputs cut more cost than fewer outputs.

## Next steps

Read [Speed and memory](/mlp3ds/technical/speed-and-memory/) to see what your size costs in a 16.7 ms frame.
