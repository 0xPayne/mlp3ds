---
title: "Choosing a network size"
description: "How to pick the number of layers and units for your task and your memory budget."
---

A network's size is three numbers: the floats that go in, the hidden units in the middle, and the numbers that come out. This site writes them as inputs-hidden-outputs, so the gesture network is 60-32-3. Your input decides the first number and your task decides the last. You choose the middle one. This page shows how to choose it and what each choice costs on a 3DS.

## Every network in the repository

Each example has one hidden layer of ReLU units:

| Network | Size | What it does |
|---|---|---|
| XOR | 2-8-2 | Gives XOR of two inputs |
| Gestures | 60-32-3 | Picks one of 3 gestures from the gyroscope |
| Paddle | 2-64-1 | Gives one number, the height where the ball will arrive |
| Digits | 784-128-10 | Picks one of 10 digits from a drawing |

## One output per answer

If the network picks an answer, give it one output per answer. The gesture network has 3 outputs for 3 gestures, and the digits network has 10 outputs for 10 digits. `mlp_softmax` turns the outputs into probabilities, and `mlp_softmax_xent` trains them.

If the network gives numbers, give it one output per number. The paddle network gives one height, so it has one output, and `mlp_mse` trains it.

Choose the answers before you ship. A weight file loads only into a graph built the same way, so adding an answer later means the player's saved weights no longer load.

## The input count is a choice too

The number of inputs comes from how you turn your input into floats. The gesture app records up to 120 frames of three gyroscope axes. It resamples each recording to 20 steps before the network sees it, so the network takes 60 floats instead of up to 360. [Feed it your own input](/mlp3ds/technical/your-own-input/) shows how to turn 3DS input into floats.

## Start with one hidden layer

One hidden layer was enough for every example in the repository. 32 hidden units were enough for 3 gestures, and 128 for 10 digits. Start with one hidden layer, sized near the example closest to your task.

A second hidden layer is one more line. No example needs one, but the API allows it:

```c
int h1 = mlp_relu(g, mlp_dense(g, x, 128));
int h2 = mlp_relu(g, mlp_dense(g, h1, 64));
int logits = mlp_dense(g, h2, 10);
```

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

The weight count drives both costs:

- **Time.** Running one sample does about one multiply-add per weight. On an Old 3DS, the gesture network runs one sample in 0.082 ms and the digits network in 5.2 ms.
- **Memory.** Each weight is a 4-byte float. A build with training also keeps a gradient and two Adam averages for every weight. A one-sample digits network takes 1,597 KB in a build with training, and 403 KB in a build without it.

When a network has many inputs, most of its weights sit in the first layer. In the digits network, 784 x 128 = 100,352 of the 101,770 weights connect the pixels to the hidden units. Fewer inputs cut more cost than fewer outputs.

[Speed and memory](/mlp3ds/technical/speed-and-memory/) has the measured times and memory for three sizes, and a program that prints the memory of any size.

## Check a size on samples it never trained on

A network can give the right answer for every sample it trained on and still fail on new ones. Check a size on samples the network has never seen, the way the repository does:

- `make test` trains the gesture network on five recordings of each gesture. Then it checks 60 new recordings, and it passes only if at least 9 in 10 are right.
- The digits app measures test accuracy on 1,000 MNIST digits that it never trains on. Trained on the console, the digits network reaches 94.6% test accuracy after 1 epoch and 97.4% after 3. An epoch is one pass over every training sample.

## Next steps

Read [Speed and memory](/mlp3ds/technical/speed-and-memory/) to see what your size costs in a 16.7 ms frame.
