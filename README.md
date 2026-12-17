# mlp3ds

[![CI](https://github.com/0xPayne/mlp3ds/actions/workflows/ci.yml/badge.svg)](https://github.com/0xPayne/mlp3ds/actions/workflows/ci.yml)

Neural networks for Nintendo 3DS homebrew. mlp3ds is a C99 library that builds multilayer perceptrons. It runs a network inside your program and trains it on the console, from data the player gives it. You can also train a network on a PC with PyTorch or Keras and load the weights on the console.

A network takes a fixed number of floats, such as 60 gyroscope readings or the 784 pixels of a drawing. It gives back a score for each answer you defined, such as each gesture or each digit. You teach it by showing it examples with the right answer.

mlp3ds needs only the C standard library and `libm`. The whole library is under 1,000 lines in six files. Every speed figure below comes from an Old 3DS, the slowest 3DS.

<p align="center">
  <img src="media/gesture.gif" height="320" alt="An Old 3DS recognizing the gestures Shake, Steer, and Nod, then answering Not one I know to a motion it was never taught">
  <img src="media/classify.gif" height="320" alt="Drawing digits on the touchscreen of an Old 3DS and recognizing them">
  <img src="media/paddle.gif" height="320" alt="A paddle game on an Old 3DS. The bottom screen's bars, one per rally, turn from pink to green as the CPU learns where the shots land">
</p>
<p align="center"><em>Three example apps on an Old 3DS. The gesture app learned Nod, Shake, and Steer from five examples each. The digit app reads digits drawn on the touchscreen. The paddle app's CPU learns where your shots land, here over 70 rallies sped up 8 times.</em></p>

To try them, download an app from the [releases](../../releases): `mlp3ds-gesture.3dsx`, `mlp3ds-paddle.3dsx`, or `mlp3ds.3dsx` for the digits. Put the file in `sdmc:/3ds/` and open it from the Homebrew Launcher. Each app shows its controls on screen.

## What you can do with it

- **Learn from the player.** The console trains while your program runs, on a thread below the main loop's priority. [`examples/3ds-gesture`](examples/3ds-gesture) learns three gyroscope gestures from five examples each, and its slowest frame stays at 16.7 ms. [Train while your game runs](https://0xpayne.github.io/mlp3ds/technical/train-while-running/) shows how.
- **Pick an answer, or predict a number.** `mlp_softmax_xent` trains a network to pick one answer, such as a gesture. `mlp_mse` trains it to give numbers, such as where a ball will land.
- **Run a network you trained on a PC.** [`tools/export_mlp3.py`](tools/export_mlp3.py) writes a PyTorch or Keras model as a weight file.
- **Ship the weights inside your `.3dsx`.** Load them from memory with `mlp_load_mem`, with no romfs and no SD card.
- **Leave out the training code.** A program that only runs a network [needs about a quarter of the memory](https://0xpayne.github.io/mlp3ds/technical/inference-only/).
- **Know the cost first.** A gesture-sized network runs one sample in half a percent of a frame. The [speed and memory table](#speed-and-memory-on-an-old-3ds) has three network sizes.

## Example

This is [`examples/xor.c`](examples/xor.c). It builds a network with 2 inputs, 8 hidden units, and 2 outputs, written 2-8-2. It trains the network on XOR and prints what it learned. `make test` builds it, runs it, and checks the answers.

```c
#include <stdio.h>
#include <string.h>
#include "mlp3ds.h"

int main(void)
{
    mlp_graph *g = mlp_new(42);                      /* seed for weight init */
    int x = mlp_input(g, 4, 2);                      /* 4 samples, 2 floats each */
    int y = mlp_input(g, 4, 2);                      /* one-hot labels */
    int hidden = mlp_relu(g, mlp_dense(g, x, 8));
    int logits = mlp_dense(g, hidden, 2);
    int probs = mlp_softmax(g, logits);
    int loss = mlp_softmax_xent(g, logits, y);
    if (mlp_error(g)) {
        printf("%s\n", mlp_error(g));
        mlp_free(g);
        return 1;
    }

    const float in[]  = { 0, 0,  0, 1,  1, 0,  1, 1 };
    const float out[] = { 1, 0,  0, 1,  0, 1,  1, 0 };   /* XOR, one-hot */
    memcpy(mlp_data(g, x), in, sizeof in);
    memcpy(mlp_data(g, y), out, sizeof out);

    for (int step = 0; step < 500; step++) {
        mlp_forward(g, loss);
        mlp_backward(g, loss);
        mlp_adam(g, 0.05f);
    }

    mlp_forward(g, probs);
    for (int i = 0; i < 4; i++) {
        int answer = mlp_argmax(g, probs, i);
        printf("%g xor %g = %d  (probability %.3f)\n", in[2 * i], in[2 * i + 1],
               answer, mlp_data(g, probs)[2 * i + answer]);
    }
    mlp_save(g, "xor.mlp3");
    mlp_free(g);
}
```

```
0 xor 0 = 0  (probability 0.997)
0 xor 1 = 1  (probability 1.000)
1 xor 0 = 1  (probability 1.000)
1 xor 1 = 0  (probability 1.000)
```

Each builder, such as `mlp_dense` or `mlp_relu`, adds a step to the network and returns its id as an `int`. You pass that id to later calls. A label is one-hot. It has one float per answer, with 1 for the right answer and 0 for the others. `logits` holds the raw scores, `probs` turns them into probabilities that add up to 1, and `loss` measures how wrong the scores are.

A failed call stores its error in the graph, and every later call does nothing. So check `mlp_error` once, after you build.

Every program follows the same steps. Build the network once, and check `mlp_error`. To run it, write the inputs through `mlp_data`, call `mlp_forward`, and get the answer with `mlp_argmax`:

```c
memcpy(mlp_data(g, x), features, sizeof features);
mlp_forward(g, probs);
int answer = mlp_argmax(g, probs, 0);
```

To train it, call `mlp_forward` and `mlp_backward` on the loss, then an optimizer step such as `mlp_adam`. [`examples/3ds-xor/main.c`](examples/3ds-xor/main.c) is the XOR example as a complete 3DS program. On an Old 3DS, its 500 training steps take 71 ms.

To predict numbers instead of picking an answer, such as where a ball will land, end the network at `mlp_dense` with no softmax. Train it with `mlp_mse(g, pred, target)`, the mean squared error. Each target row holds the numbers that sample should give. [`examples/3ds-paddle`](examples/3ds-paddle) predicts where a ball will land this way.

## Documentation

The [documentation site](https://0xpayne.github.io/mlp3ds/) teaches the library from the first network to a game that learns from the player:

- **[Get started](https://0xpayne.github.io/mlp3ds/get-started/)** builds, trains, and runs a network on your PC, then on your 3DS. It assumes you know C and devkitPro, and nothing about neural networks.
- **[Guides](https://0xpayne.github.io/mlp3ds/technical/your-own-input/)** cover one job each: turn 3DS input into floats, answer "not one I know", train while your game runs, keep what the player taught, train on a PC, build the weights into your program, and leave out the training code.
- **[Concepts](https://0xpayne.github.io/mlp3ds/technical/how-it-works/)** explain how a graph runs, how to choose a network size, and what a network costs in speed and memory.
- **[API reference](https://0xpayne.github.io/mlp3ds/reference/)** describes every function in [`include/mlp3ds.h`](include/mlp3ds.h), the weight file format, and `tools/export_mlp3.py`.

## Add it to your 3DS project

Copy `include/mlp3ds.h` and `src/` into a devkitPro 3DS template, or install the library from a [release](../../releases) into devkitPro's portlibs. [Run it on your 3DS](https://0xpayne.github.io/mlp3ds/get-started/run-on-3ds/) has the Makefile lines for both.

## Speed and memory on an Old 3DS

[`tools/bench-3ds`](tools/bench-3ds/main.c) measured the times on an Old 3DS, which has a 268 MHz ARM11 with no NEON. mlp3ds runs on one core. A frame at 60 fps takes 16.7 ms.

| Network | Run one sample | Train on 16 samples | Memory to run | Memory to train |
|---|---|---|---|---|
| XOR 2-8-2 | 0.009 ms | 0.30 ms | 1.2 KB | 5.3 KB |
| Gestures 60-32-3 | 0.082 ms | 4.0 ms | 9.6 KB | 50 KB |
| Digits 784-128-10 | 5.2 ms | 152 ms | 403 KB | 1,692 KB |

A gesture-sized network runs one sample in half a percent of a frame. One training step takes a quarter of a frame, so a training thread can run between frames.

Each time is the median of 7 rounds. A training step is forward, backward, and Adam. Memory to run is `mlp_bytes` of a one-sample graph built with `-DMLP3DS_NO_TRAINING`, measured on a PC, where it matches the 3DS within 0.3 KB. Memory to train is `mlp_bytes` of the 16-sample training graph.

The bench's inputs are random, so none are zero. Real inputs with zeros run faster, because the matrix multiply skips zeros. A drawn digit has about 150 nonzero pixels out of 784, and the digit app runs one in 1.23 ms. Trained on the console at about 260 digits a second, the digit network reaches 94.6% test accuracy after 1 epoch and 97.4% after 3.

A build with `-DMLP3DS_NO_TRAINING` keeps no gradients and no optimizer state. A one-sample digit network drops from 1,597 KB to 403 KB, the XOR network from 1.8 KB to 1.2 KB, and the library's code from 9.8 KB to 7.1 KB.

<p align="center">
  <img src="media/training.gif" width="300" alt="Training from scratch on MNIST on an Old 3DS, with the loss falling">
</p>
<p align="center"><em>The digit app training a new network on 55,000 MNIST digits on an Old 3DS, 13 minutes sped up 50 times.</em></p>

The New 3DS has not been measured yet.

## Build and test

The library and its tests need a C99 compiler and `make`. The digit tests need MNIST, so fetch it first:

```sh
./tools/fetch_mnist.sh                         # MNIST into data/
make test                                      # unit tests and gradient checks, with ASan and UBSan
./build/train_mnist data out.mlp3 5 1          # train the digit network on a PC for 5 epochs with seed 1
```

The 3DS apps need [devkitPro](https://devkitpro.org/wiki/Getting_Started) with `3ds-dev` installed. Build one app with `make -C`, or build both apps and the library into `build/release/` with `make release-3ds`:

```sh
make -C examples/3ds-gesture
make -C examples/3ds-digits                    # needs tools/fetch_mnist.sh first
make release-3ds
```

To add an op or change the library, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Credits

mlp3ds uses work by these people and projects:

- MNIST by Yann LeCun, Corinna Cortes, and Christopher Burges. It is distributed under the Creative Commons Attribution-Share Alike 3.0 license. MNIST is bundled in `mlp3ds.3dsx`, and the shipped weights in `examples/3ds-digits/romfs/digits.mlp3` were trained on it.
- [devkitPro](https://devkitpro.org), whose devkitARM, libctru, citro2d, and citro3d build the example apps.
- [3ds-recorder](https://github.com/BolgarMaxym97/3ds-recorder), which recorded the digit GIFs on a real Old 3DS.

## License

The code is MIT. MNIST and the weights trained on it keep MNIST's license, above.
