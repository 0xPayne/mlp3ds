---
title: "Speed and memory"
description: "How fast mlp3ds runs and trains on an Old 3DS, how much memory each network takes, and why real inputs run faster than the table."
---

Every time on this page comes from an Old 3DS, the slowest 3DS. It has a 268 MHz ARM11 with no NEON, and mlp3ds runs on one of its cores. A game at 60 frames a second has 16.7 ms per frame, so each time below is a share of that budget.

## The numbers

| Network | Run one sample | Train on 16 samples | Memory to run | Memory to train |
|---|---|---|---|---|
| XOR 2-8-2 | 0.009 ms | 0.30 ms | 1.2 KB | 5.3 KB |
| Gestures 60-32-3 | 0.082 ms | 4.0 ms | 9.6 KB | 50 KB |
| Digits 784-128-10 | 5.2 ms | 152 ms | 403 KB | 1,692 KB |

Each column means one thing:

- "Run one sample" is one call to `mlp_forward` for one sample. This is inference.
- "Train on 16 samples" is one training step on a batch of 16: `mlp_forward`, `mlp_backward`, and `mlp_adam`.
- "Memory to run" is what a one-sample graph holds in a build without training.
- "Memory to train" is what a 16-sample graph holds in a build with training.

[`tools/bench-3ds`](https://github.com/0xPayne/mlp3ds/blob/main/tools/bench-3ds/main.c) measured the times. It is a 3DS program in the repository that builds each network and times its calls on the console. [How the numbers were measured](#how-the-numbers-were-measured) has the details.

## What fits in a 16.7 ms frame

The XOR network runs one sample in 0.009 ms and takes a training step in 0.30 ms. Both fit in a frame many times over.

The gesture network runs one sample in 0.082 ms, half a percent of a frame. A training step takes 4.0 ms, a quarter of a frame. A training thread can run between frames without delaying one. The [gesture app](/mlp3ds/technical/examples/gesture/) trains this way, and its slowest frame stays at 16.7 ms.

The digits network runs one sample in 5.2 ms with the bench's inputs, and in 1.23 ms for a real drawing, because a drawing is mostly zeros. [Zeros make the matrix multiply faster](#zeros-make-the-matrix-multiply-faster) explains why. A training step on 16 samples takes 152 ms, which is longer than nine frames. Training a network this size from scratch takes minutes, not frames.

At 152 ms per 16 samples, the bench trains about 105 samples a second. The [digits app](/mlp3ds/technical/examples/digits/) trains at about 260 digits a second on the same console. Two things in its code make each sample cheaper than in the bench. Its inputs are MNIST digits, and most pixels of a digit are 0, which the matrix multiply skips. Its batch is 32 digits, not 16. The matrix multiply reads each row of weights once per batch, so a batch of 32 shares each read among twice as many samples.

The digits app measures accuracy on 1,000 MNIST digits it never trains on. Trained from scratch on the console, the digits network reaches 94.6% accuracy on them after 1 epoch and 97.4% after 3. An epoch is one pass over every training sample.

## Zeros make the matrix multiply faster

The bench fills its inputs with random numbers, so none of them is zero. Real inputs often have zeros, and the matrix multiply skips them. A zero input adds nothing to any sum, so the matrix multiply doesn't read that input's row of weights.

A drawn digit has about 150 nonzero pixels out of 784. The digits app runs one in 1.23 ms, against 5.2 ms in the table. The table's run times are the cost with no zeros. If your inputs are mostly zeros, your network runs faster than the table says.

The skip works during training too, in both `mlp_forward` and `mlp_backward`.

## Why training needs more memory

When you only run a network, each weight is one float. In a build with training, each weight also has a gradient and two running averages for Adam, so it takes four floats. Every node computed from the inputs gets a gradient too.

Build with `-DMLP3DS_NO_TRAINING` to leave all of that out. A one-sample digits graph holds 1,597 KB in a build with training, and 403 KB in a build without it, about a quarter. A small network saves less. The one-sample XOR graph drops from 1.8 KB to 1.2 KB. The library's code also shrinks, from 9.8 KB to 7.1 KB. [Leave out the training code](/mlp3ds/technical/inference-only/) shows the build flags.

The table's 1,692 KB is larger than 1,597 KB because it is the 16-sample training graph. Its inputs, and every node computed from them, hold 16 rows instead of 1.

## How the numbers were measured

[`tools/bench-3ds/main.c`](https://github.com/0xPayne/mlp3ds/blob/main/tools/bench-3ds/main.c) measured the times on the console:

- It builds each network like the examples: inputs, one hidden layer of ReLU units, and a softmax.
- It repeats each call until a round lasts at least 20 ms, and divides the round's time by the number of calls.
- Each time in the table is the median of 7 rounds.

Memory comes from `mlp_bytes`. Memory to train is `mlp_bytes` of the bench's 16-sample training graph, on the console. The bench builds the library with training, so memory to run comes from a PC build with `-DMLP3DS_NO_TRAINING`.

A 64-bit PC reports 0.26 KB more than the 3DS for each graph in the table. A pointer is 8 bytes on a 64-bit PC and 4 bytes on the 3DS. Each node holds 4 pointers, and these graphs have room for 16 nodes, so the node list is 256 bytes larger on a PC. The graph itself holds 2 more pointers, which makes 264 bytes, or 0.26 KB. That is why the XOR network's memory to train is 5.3 KB on the console and 5.6 KB on a PC. For the same reason, each memory to run in the table is 0.26 KB above what the console would report.

The New 3DS has not been measured yet.

## Next steps

Read [Measure your network](/mlp3ds/technical/measure/) to get these numbers for your own network size.
