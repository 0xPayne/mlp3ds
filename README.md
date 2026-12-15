# mlp3ds

[![CI](https://github.com/0xPayne/mlp3ds/actions/workflows/ci.yml/badge.svg)](https://github.com/0xPayne/mlp3ds/actions/workflows/ci.yml)

Neural networks for Nintendo 3DS homebrew. mlp3ds is a C99 library that runs a network inside your program and trains it on the console, from data the player gives it. You can also train a network on a PC with PyTorch or Keras and load the weights on the 3DS.

It needs only the C standard library and `libm`. The whole library is 922 lines in six files, and every number below was measured on an Old 3DS, the slowest model.

<p align="center">
  <img src="media/gesture.gif" width="300" alt="An Old 3DS recognizing the gestures Shake, Steer and Nod, then answering Not one I know to a motion it was never taught">
  <img src="media/classify.gif" width="300" alt="Drawing digits on the touchscreen of an Old 3DS and reading them">
</p>
<p align="center"><em>Two example apps on an Old 3DS. On the left, the console learned Nod, Shake and Steer from five examples each, and it turns down a motion it was never taught. On the right, it reads digits drawn on the touchscreen.</em></p>

## What you can do with it

- **Learn from the player.** The console trains while your program runs. [`examples/3ds-gesture`](examples/3ds-gesture) learns three gyroscope gestures from five examples each. It trains on a thread below the main loop's priority, and its slowest frame stays at about 17 ms, one frame at 60 fps.
- **Run a network you trained on a PC.** [`tools/export_mlp3.py`](tools/export_mlp3.py) writes a PyTorch or Keras model as a weight file and prints the C that builds the same network.
- **Ship the weights inside your `.3dsx`.** Put the weight file in the template's `data/` folder and load it from memory with `mlp_load_mem`.
- **Leave out the training code.** With `-DMLP3DS_NO_TRAINING`, a network that only reads keeps no training state. The 784-128-10 digit network then takes 403 KB instead of 1,597 KB.
- **Know the cost first.** A gesture-sized network reads one sample in 0.082 ms, half a percent of a frame. The [speed and memory table](#speed-and-memory-on-an-old-3ds) has three network sizes.

## Add it to your 3DS project

Start from the devkitPro 3DS template, then copy the source or install the library.

### Copy the source

1. Copy `include/mlp3ds.h` into your project's `include/` folder.
2. Copy the `src/` folder into your project as `source/mlp3ds/`.
3. Add the folder to `SOURCES` in the template Makefile:

   ```make
   SOURCES := source source/mlp3ds
   ```

The template already links `-lm`. Every library file starts with `mlp_`, so none clashes with your own file names.

### Install the library

Each [release](../../releases) has `mlp3ds-3ds.tar.gz`. Unpack it into devkitPro's portlibs, or run `make install-3ds` in a clone of this repository:

```sh
tar -xzf mlp3ds-3ds.tar.gz -C $DEVKITPRO/portlibs/3ds
```

Then change two lines of the template Makefile:

```make
LIBS	:= -lmlp3ds -lctru -lm
LIBDIRS	:= $(PORTLIBS) $(CTRULIB)
```

CI builds [`examples/3ds-xor`](examples/3ds-xor/main.c) and [`examples/3ds-embedded`](examples/3ds-embedded/main.c) both ways, on a fresh copy of the template, with [`tools/check_3ds_template.sh`](tools/check_3ds_template.sh).

The header works from C and C++. On a PC, compile `src/*.c` with your program and pass `-Iinclude`.

## Example

This is [`examples/xor.c`](examples/xor.c). It builds a 2-8-2 network, trains it on XOR and prints what it learned. `make test` builds it, runs it and checks the answers.

```c
#include <stdio.h>
#include <string.h>
#include "mlp3ds.h"

int main(void)
{
    mlp_graph *g = mlp_new(42);                      /* seed for weight init */
    int x = mlp_input(g, 4, 2);                      /* 4 samples, 2 features */
    int y = mlp_input(g, 4, 2);                      /* one-hot labels */
    int hidden = mlp_relu(g, mlp_dense(g, x, 8));
    int logits = mlp_dense(g, hidden, 2);
    int probs = mlp_softmax(g, logits);
    int loss = mlp_softmax_xent(g, logits, y);
    if (mlp_error(g)) {
        printf("%s\n", mlp_error(g));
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
    for (int i = 0; i < 4; i++)
        printf("%g xor %g = 1 with p %.3f\n",
               in[2 * i], in[2 * i + 1], mlp_data(g, probs)[2 * i + 1]);
    mlp_save(g, "xor.mlp3");
    mlp_free(g);
}
```

```
0 xor 0 = 1 with p 0.003
0 xor 1 = 1 with p 1.000
1 xor 0 = 1 with p 1.000
1 xor 1 = 1 with p 0.000
```

Every program follows the same steps. Build the network once and check `mlp_error`. Write inputs through `mlp_data`, call `mlp_forward`, and read the output through `mlp_data` or `mlp_argmax`. To train, add `mlp_backward` and an optimizer step such as `mlp_adam`.

[`examples/3ds-xor/main.c`](examples/3ds-xor/main.c) is a complete 3DS program that trains a 2-8-2 network on XOR. On an Old 3DS, its 500 training steps take 71 ms.

## Get a network onto the console

You can train a network on the console, or train it on a PC and bring the weights over.

### Train it on the console

Train on a thread with a lower priority than the main loop. Training then uses only the time the main loop spends waiting for the screen, and never delays a frame.

Use two graphs built the same way. The training graph takes a batch, such as 16 samples. The playing graph takes one sample, for the main loop. After some training steps, copy the weights across:

```c
mlp_copy_params(play, train);
```

Hold a lock around the copy and around each read of `play`. [`examples/3ds-gesture/main.c`](examples/3ds-gesture/main.c) does all of this with libctru threads.

### Train it on a PC

[`tools/export_mlp3.py`](tools/export_mlp3.py) writes a PyTorch `nn.Sequential` as a weight file. It needs numpy.

```python
import sys
sys.path.insert(0, "path/to/mlp3ds/tools")
from export_mlp3 import export

model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
# ... train it ...
export(model, "net.mlp3")
```

The weight file holds only the weights, so the 3DS program must build the same network. `export` prints the C that does:

```c
int x = mlp_input(g, 1, 784);
int h1 = mlp_relu(g, mlp_dense(g, x, 128));
int out = mlp_dense(g, h1, 10);
```

Then `mlp_load(g, "net.mlp3")` fills in the weights. Change the `1` in `mlp_input` to the number of samples you want to run at once.

`export` handles `Linear`, `ReLU`, `LeakyReLU` with the default slope, `Sigmoid`, `Tanh` and `Softmax(dim=1)`. It skips `Dropout`, `Identity` and `Flatten`, and stops with an error that names any other layer. A model trained with `nn.CrossEntropyLoss` ends at its last `Linear`, so the C network gives scores, not probabilities. `mlp_argmax` picks the same class either way.

For Keras, pass the weights to `write_mlp3(path, params)`. The comment at the top of [`tools/export_mlp3.py`](tools/export_mlp3.py) shows the one line it takes. `write_mlp3` doesn't print C, so write the matching network yourself.

`make test-export` exports a PyTorch model and a Keras model, loads each in C, and checks that C gives the same outputs. It needs numpy, torch and keras.

### Build the weights into the program

Put the weight file in the template's `data/` folder with a `.bin` extension, such as `data/net.bin`. The template turns it into `net_bin` and `net_bin_size`, declared in `net_bin.h`:

```c
#include "net_bin.h"

mlp_load_mem(g, net_bin, net_bin_size);
```

The program then needs no romfs and no SD card access for its weights. [`examples/3ds-embedded/main.c`](examples/3ds-embedded/main.c) does this. To keep weights the player trained, `mlp_save_mem` writes them to a buffer for your save data.

## Leave out the training code

If your program only runs a network and never trains it, add a line under the template's other `CFLAGS` lines:

```make
CFLAGS	+=	-DMLP3DS_NO_TRAINING
```

With the installed library, link `-lmlp3ds-infer` instead of `-lmlp3ds` and keep the `CFLAGS` line.

Graphs then keep no gradients and no optimizer state, which cuts their memory to about a quarter. The library's code shrinks from 9.3 KB to 6.7 KB. `mlp_backward`, `mlp_sgd`, `mlp_adam` and `mlp_grad` are left out, so a call to one fails to build. CI builds `examples/3ds-embedded` this way.

## Speed and memory on an Old 3DS

Measured on an Old 3DS (268 MHz ARM11, one core, no NEON) with [`tools/bench-3ds`](tools/bench-3ds/main.c). A frame at 60 fps is 16.7 ms.

| Network | Read one sample | Train on 16 samples | Memory to read | Memory to train |
|---|---|---|---|---|
| XOR 2-8-2 | 0.009 ms | 0.30 ms | 1.2 KB | 5.3 KB |
| Gestures 60-32-3 | 0.082 ms | 4.0 ms | 9.6 KB | 50 KB |
| Digits 784-128-10 | 5.2 ms | 152 ms | 403 KB | 1,692 KB |

A gesture-sized network reads in half a percent of a frame. One training step takes a quarter of a frame, so a thread below the main loop's priority can train it between frames, as `examples/3ds-gesture` does.

Times are the median of 7 rounds, and two runs agreed within 1%. A training step is forward, backward and Adam. Memory to read is with `-DMLP3DS_NO_TRAINING`. The inputs are random, so none are zero. Real inputs with zeros run faster, because matmul skips multiplications by zero.

The digit app shows that. An MNIST drawing has 150 nonzero pixels out of 784 on average, so reading one takes 1.23 ms instead of 5.2. In the app:

| | |
|---|---|
| Training | about 270 digits/s |
| Test accuracy, trained on the console | 94.6% after 1 epoch, 97.4% after 3 |

The app loaded 55,000 of MNIST's 60,000 training digits into the memory left over. On a PC the same network reaches 97.7% after 5 epochs.

The New 3DS has not been measured yet.

## Example apps

| Example | What it shows | Build |
|---|---|---|
| [`examples/3ds-gesture`](examples/3ds-gesture) | Learns gestures from the gyroscope while it runs | `make -C examples/3ds-gesture` |
| [`examples/3ds-digits`](examples/3ds-digits) | Reads drawn digits, and learns from your corrections | `make -C examples/3ds-digits` |
| [`examples/3ds-xor`](examples/3ds-xor/main.c) | The smallest 3DS program that trains | through the template |
| [`examples/3ds-embedded`](examples/3ds-embedded/main.c) | Weights built into the program, no training code | through the template |
| [`examples/xor.c`](examples/xor.c) | The example above, on a PC | `make test` |
| [`tools/bench-3ds`](tools/bench-3ds/main.c) | The speed and memory table | through the template |

Each [release](../../releases) has the two apps built: `mlp3ds-gesture.3dsx` and `mlp3ds.3dsx`. Put one in `sdmc:/3ds/` and open it from the Homebrew Launcher.

### Gestures

Pick a gesture with the D-pad. Hold A, do the gesture, and let go of A. After two examples of each gesture the console starts training, and five of each works well. Then hold B, do a motion, and let go to test it.

| Button | Action |
|---|---|
| D-pad left and right | Pick the gesture to teach |
| A, held | Record an example of that gesture |
| B, held | Record a motion and recognize it |
| START | Quit |

The network always names one of the gestures, because its probabilities add up to 1. So the example also measures how far a motion is from the nearest example you taught of that gesture. Past a distance of 1.0 it answers "Not one I know". A motion close to a taught gesture, but not the same, needs a few more examples to tell apart.

The gesture code in [`gesture.c`](examples/3ds-gesture/gesture.c) is plain C. `make test` trains it on made-up gyroscope recordings and checks that it turns down motions it was never taught.

### Digits

<p align="center">
  <img src="media/training.gif" width="300" alt="Training from scratch on MNIST on an Old 3DS, with the loss falling">
</p>
<p align="center"><em>Training a fresh network on 55,000 MNIST digits on an Old 3DS, 13 minutes sped up 50 times.</em></p>

Draw a digit on the touchscreen. If the app reads it wrong, tap the right digit under the canvas. The app takes 10 Adam steps on your drawing, mixed with MNIST digits so it doesn't forget the rest, and saves the new weights to `sdmc:/3ds/mlp3ds/`.

| Button | Action |
|---|---|
| Touchscreen | Draw. Tap a digit key to teach it |
| B | Clear the canvas |
| X | Train a new network from scratch, or stop |
| Y | Go back to the shipped weights |
| SELECT | Benchmark this console |
| START | Quit |

`mlp3ds.3dsx` is about 55 MB, because MNIST is bundled so the console can train. The PC and the console share the network definition and the drawing rasterizer in [`digits.c`](examples/3ds-digits/digits.c). The shipped weights were trained on a PC with [`train_mnist.c`](examples/3ds-digits/train_mnist.c), and the 3DS loads them unchanged.

## How it works

You build the network once, then run it as many times as you like. Each builder, such as `mlp_relu`, adds a node to the graph and returns its id as an `int`. `mlp_dense` adds four nodes: the weights, the bias, a matmul and an add. It returns the add. A node can only read nodes built before it, so the build order is also the run order. `mlp_forward(g, node)` runs every node up to `node` in build order. `mlp_backward(g, loss)` runs them in reverse and fills in every gradient.

Every value is a matrix of floats with one sample per row. `mlp_input(g, 32, 784)` holds up to 32 samples of 784 numbers. `mlp_set_batch(g, n)` makes the whole graph use only the first `n` rows. The digit app trains its graph on 32 digits at a time and uses the same graph to read a single drawing.

All memory is allocated while you build. Forward, backward and the optimizers never allocate, so a graph that builds can train without running out of memory.

When a call fails, for example on mismatched shapes or with no memory left, the graph keeps the first error message. Later builders, forward and backward passes, and optimizer steps then do nothing. Check `mlp_error(g)` once after building instead of after every call.

Starting weights come from a xorshift generator seeded by `mlp_new`, so the same seed always gives the same starting weights.

## API

All of it is in [`include/mlp3ds.h`](include/mlp3ds.h), in this order. `MLP3DS_VERSION` holds the version as a string, and `MLP3DS_VERSION_MAJOR`, `_MINOR` and `_PATCH` hold it as numbers.

| Function | What it does |
|---|---|
| `mlp_new(seed)`, `mlp_free(g)` | Create and free a graph |
| `mlp_error(g)` | The first error message, or `NULL` |
| `mlp_input(g, rows, cols)` | A matrix you fill before each forward pass |
| `mlp_dense(g, x, units)` | `x W + b`, with `W` initialized He-uniform and `b` at zero |
| `mlp_relu(g, x)` | `max(x, 0)` |
| `mlp_leaky_relu(g, x)` | `x` when positive, `0.01 x` otherwise |
| `mlp_sigmoid(g, x)` | `1 / (1 + e^-x)` |
| `mlp_tanh(g, x)` | `tanh(x)` |
| `mlp_softmax(g, x)` | Softmax over each row |
| `mlp_softmax_xent(g, logits, labels)` | Mean cross-entropy of `softmax(logits)` against one-hot labels. A 1x1 loss |
| `mlp_param(g, rows, cols)` | A trained matrix, starting at zero. `mlp_dense` is built from this and the next two |
| `mlp_matmul(g, a, b)` | `a b` |
| `mlp_add_bias(g, x, b)` | `x + b`, with `b` a 1 x cols row added to every row |
| `mlp_set_batch(g, rows)` | Use the first `rows` rows of every input |
| `mlp_forward(g, node)` | Run every node up to and including `node` |
| `mlp_data(g, node)` | A pointer to a node's values, row after row |
| `mlp_rows(g, node)`, `mlp_cols(g, node)` | A node's live rows and its columns |
| `mlp_argmax(g, node, row)` | The column of a row's largest value, which is the predicted class of a softmax |
| `mlp_backward(g, loss)` | Fill the gradients of every node up to `loss` |
| `mlp_adam(g, lr)` | One Adam step, with β1 0.9 and β2 0.999 |
| `mlp_sgd(g, lr, momentum)` | One SGD step with momentum |
| `mlp_grad(g, node)` | A pointer to a node's gradients |
| `mlp_save(g, path)`, `mlp_load(g, path)` | Write or read every param. A failed load leaves the graph unchanged |
| `mlp_save_mem(g, buf, size)`, `mlp_load_mem(g, data, size)` | The same, to and from memory |
| `mlp_save_size(g)` | The bytes a save takes |
| `mlp_copy_params(dst, src)` | Copy every param into another graph built the same way. A failed copy leaves `dst` unchanged |
| `mlp_bytes(g)` | The memory the graph holds |

`mlp_backward`, `mlp_adam`, `mlp_sgd` and `mlp_grad` are left out of a build with `-DMLP3DS_NO_TRAINING`.

Weight files start with `MLP3` and a version number, then the param count. Each param follows as rows, cols and float32 data, in the machine's byte order. x86, ARM and the 3DS are all little-endian, so a file saved on one loads on the others. Loading checks every shape against the graph before it changes any weight.

## Adding an op

Each op is a row in the `mlp__ops` table at the bottom of `src/mlp_ops.c`. Wrap each backward function in `TRAINING_ONLY(...)` so a build with `-DMLP3DS_NO_TRAINING` leaves it out.

### An activation

An activation applies one function to each number. Adding one takes five steps:

1. Add `OP_YOURS` to the `mlp_op` enum in `src/mlp_internal.h`.
2. In `src/mlp_ops.c`, write the function and its derivative, with the derivative written in terms of the output `y`. Add both to the `activations` table. Sigmoid looks like this:

   ```c
   static float sigmoid(float x)       { return 1.0f / (1.0f + expf(-x)); }
   static float sigmoid_df(float y)    { return y * (1.0f - y); }
   ```

   ```c
       [OP_SIGMOID]    = { sigmoid, TRAINING_ONLY(sigmoid_df) },
   ```

3. Add a builder next to the others, and a row in `mlp__ops` that points at the shared kernels:

   ```c
   int mlp_sigmoid(mlp_graph *g, int x)    { return activation(g, OP_SIGMOID, x); }
   ```

   ```c
       [OP_SIGMOID]      = { 1, activation_forward, TRAINING_ONLY(activation_backward) },
   ```

4. Declare the builder in `include/mlp3ds.h` and add it to the `activations` list in `tests/test.c`. The tests then check its gradient and that it can learn XOR. Add its expected values to `test_activation_values`.
5. Add the derivative's name to `TRAINING_CODE` in the `Makefile`. `make test` then checks that an inference build leaves it out.

### Any other op

Any other op takes six steps in five files. `add_bias` is a short one to copy.

1. Add `OP_YOURS` to the `mlp_op` enum in `src/mlp_internal.h`.
2. In `src/mlp_ops.c`, write the builder. It checks the inputs' shapes and calls `mlp__push`:

   ```c
   int mlp_add_bias(mlp_graph *g, int x, int bias)
   {
       if (!check_inputs(g, x, bias))
           return -1;
       if (NODE(bias)->cap != 1 || NODE(bias)->cols != NODE(x)->cols)
           return mlp__fail(g, "add_bias: bias must be 1 x cols(x)");
       return mlp__push(g, OP_ADD_BIAS, x, bias, NODE(x)->cap, NODE(x)->cols);
   }
   ```

3. Write the forward and backward kernels. Forward fills `n->val` for `n->rows` rows. Backward adds into the grads of its inputs with `+=`, because a node can feed more than one consumer. A graph input has no grad, so check for `NULL` before writing to it.

   ```c
   static void add_bias_backward(mlp_graph *g, mlp_node *y)
   {
       mlp_node *x = NODE(y->a), *b = NODE(y->b);
       for (int i = 0; i < y->rows; i++) {
           const float *dy = y->grad + i * y->cols;
           for (int j = 0; j < y->cols; j++) {
               if (x->grad)
                   x->grad[i * y->cols + j] += dy[j];
               if (b->grad)
                   b->grad[j] += dy[j];
           }
       }
   }
   ```

4. Add a row to `mlp__ops`, with the backward in `TRAINING_ONLY(...)`. Set `rowwise` to 1 when the output has one row per input row. The output's row count then follows `mlp_set_batch`.
5. Declare the builder in `include/mlp3ds.h`, and add a gradient check to `tests/test.c` like `test_grad_add_bias`. The check compares your backward against finite differences.
6. Add the backward's name to `TRAINING_CODE` in the `Makefile`.

New optimizers go in `src/mlp_optim.c` and loop over the `OP_PARAM` nodes.

## Building and testing

The library and its tests need a C99 compiler and `make`. The digit tests need MNIST, so fetch it first:

```sh
./tools/fetch_mnist.sh                         # MNIST into data/
make test                                      # unit tests and gradient checks, with ASan and UBSan
./build/train_mnist data out.mlp3 5 1          # train the digit network on a PC: epochs, seed
```

The 3DS apps need [devkitPro](https://devkitpro.org/wiki/Getting_Started) with `3ds-dev` installed. `make release-3ds` builds both apps and the library into `build/release/`:

```sh
make -C examples/3ds-gesture
make -C examples/3ds-digits                    # needs tools/fetch_mnist.sh first
make release-3ds
```

## Credits

- MNIST by Yann LeCun, Corinna Cortes and Christopher Burges. It is distributed under the Creative Commons Attribution-Share Alike 3.0 license. MNIST is bundled in `mlp3ds.3dsx`, and the shipped weights in `examples/3ds-digits/romfs/digits.mlp3` were trained on it.
- [devkitPro](https://devkitpro.org), whose devkitARM, libctru, citro2d and citro3d build the example apps.
- [3ds-recorder](https://github.com/BolgarMaxym97/3ds-recorder), which recorded the digit GIFs on a real Old 3DS.

## License

The code is MIT. MNIST and the weights trained on it keep MNIST's license, above.
