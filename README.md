# mlp3ds

[![CI](https://github.com/0xPayne/mlp3ds/actions/workflows/ci.yml/badge.svg)](https://github.com/0xPayne/mlp3ds/actions/workflows/ci.yml)

Neural networks for Nintendo 3DS homebrew. mlp3ds is a C99 library that runs a network inside your program and trains it on the console, from data the player gives it. You can also train a network on a PC with PyTorch or Keras and load the weights on the console.

A network takes a fixed number of floats, such as 60 gyroscope readings or the 784 pixels of a drawing. It gives back a score for each answer you defined, such as each gesture or each digit. You teach it by showing it examples with the right answer.

mlp3ds needs only the C standard library and `libm`. The whole library is 922 lines in six files. Every speed and memory figure below comes from an Old 3DS, the slowest 3DS.

<p align="center">
  <img src="media/gesture.gif" width="300" alt="An Old 3DS recognizing the gestures Shake, Steer, and Nod, then answering Not one I know to a motion it was never taught">
  <img src="media/classify.gif" width="300" alt="Drawing digits on the touchscreen of an Old 3DS and recognizing them">
</p>
<p align="center"><em>Two example apps on an Old 3DS. On the left, the console learned Nod, Shake, and Steer from five examples each. It answers "Not one I know" to a motion it was never taught. On the right, it recognizes digits drawn on the touchscreen.</em></p>

To try them, download `mlp3ds-gesture.3dsx` or `mlp3ds.3dsx` from the [releases](../../releases). Put the file in `sdmc:/3ds/` and open it from the Homebrew Launcher.

## What you can do with it

mlp3ds lets your program do five things:

- **Learn from the player.** The console trains while your program runs. [`examples/3ds-gesture`](examples/3ds-gesture) learns three gyroscope gestures from five examples each. It trains on a thread below the main loop's priority. Its slowest frame takes about 17 ms, against 16.7 ms for a frame at 60 fps.
- **Run a network you trained on a PC.** [`tools/export_mlp3.py`](tools/export_mlp3.py) writes a PyTorch or Keras model as a weight file. For PyTorch, it also prints the C that builds the same network.
- **Ship the weights inside your `.3dsx`.** Put the weight file in the template's `data/` folder and load it from memory with `mlp_load_mem`.
- **Leave out the training code.** With `-DMLP3DS_NO_TRAINING`, a network keeps no training state. A 784-128-10 network that runs one sample then takes 403 KB instead of 1,597 KB.
- **Know the cost first.** A gesture-sized network runs one sample in 0.082 ms, half a percent of a frame. The [speed and memory table](#speed-and-memory-on-an-old-3ds) has three network sizes.

## Add it to your 3DS project

Start from the devkitPro 3DS template. Then copy the source or install the library.

### Copy the source

Copy one file and one folder, and change one Makefile line:

1. Create an `include/` folder in your project, and copy `include/mlp3ds.h` into it. The template Makefile already searches `include/`.
2. Copy the `src/` folder into your project as `source/mlp3ds/`.
3. Add the folder to `SOURCES` in the template Makefile:

   ```make
   SOURCES := source source/mlp3ds
   ```

The template already links `-lm`. Every library file starts with `mlp_`, so none clashes with your own file names.

### Install the library

Each [release](../../releases) has `mlp3ds-3ds.tar.gz`. Unpack it into devkitPro's portlibs:

```sh
tar -xzf mlp3ds-3ds.tar.gz -C $DEVKITPRO/portlibs/3ds
```

Or run `make install-3ds` in a clone of this repository. Then change two lines of the template Makefile:

```make
LIBS	:= -lmlp3ds -lctru -lm
LIBDIRS	:= $(PORTLIBS) $(CTRULIB)
```

CI builds [`examples/3ds-xor`](examples/3ds-xor/main.c) and [`examples/3ds-embedded`](examples/3ds-embedded/main.c) both ways on a fresh copy of the template.

The header works from C and C++. On a PC, compile `src/*.c` with your program and pass `-Iinclude`.

## Example

This is [`examples/xor.c`](examples/xor.c). It builds a 2-8-2 network, trains it on XOR, and prints what it learned. `make test` builds it, runs it, and checks the answers. [`examples/3ds-xor/main.c`](examples/3ds-xor/main.c) is the same idea as a complete 3DS program. On an Old 3DS, its 500 training steps take 71 ms.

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

Every program follows the same steps. Build the network once, and check `mlp_error`. To run it, write the inputs through `mlp_data`, call `mlp_forward`, and get the answer with `mlp_argmax`:

```c
memcpy(mlp_data(g, x), features, sizeof features);
mlp_forward(g, probs);
int answer = mlp_argmax(g, probs, 0);
```

To train it, call `mlp_forward` and `mlp_backward` on the loss, then an optimizer step such as `mlp_adam`.

## Feed it your own input

A network needs the same number of floats for every sample, scaled to be near 1. The two example apps show how to get there from 3DS input:

- [`examples/3ds-gesture`](examples/3ds-gesture) reads `hidGyroRead` every frame and divides by the console's calibration, about 14.375, to get degrees a second. It resamples each recording to 20 steps of 3 axes, which gives 60 floats, and divides them by their RMS. `gesture_features` in [`gesture.c`](examples/3ds-gesture/gesture.c) does this.
- [`examples/3ds-digits`](examples/3ds-digits) turns the touchscreen points from `hidTouchRead` into a 28x28 image of 784 floats from 0 to 1. `digits_rasterize` in [`digits.c`](examples/3ds-digits/digits.c) does this.

Labels are one-hot. A label has one float per answer, with 1 for the right answer and 0 for the others.

For the network's size, give it one output per answer and start with one hidden layer. 32 hidden units were enough for 3 gestures, and 128 for 10 digits. The [speed and memory table](#speed-and-memory-on-an-old-3ds) shows what each size costs.

A network always picks one of its answers, even for input it was never taught, because its scores add up to 1. To answer "none of these", compare the input with the examples you taught. `gesture_distance` in [`gesture.c`](examples/3ds-gesture/gesture.c) measures the distance to the nearest example of the picked gesture.

## Get a network onto the console

You can train a network on the console, or train it on a PC and bring the weights over.

### Train it on the console

Train on a thread with a lower priority than the main loop. On the 3DS, a larger number is a lower priority. Read the main thread's priority, and start the training thread one step lower:

```c
s32 prio;
svcGetThreadPriority(&prio, CUR_THREAD_HANDLE);
Thread worker = threadCreate(train_thread, NULL, 64 * 1024, prio + 1, -2, false);
```

Training then runs while the main loop waits in `gspWaitForVBlank`.

Build the network twice, as two `mlp_graph` objects. The training graph takes a batch, such as 16 samples. The playing graph takes one sample, for the main loop. Every few training steps, copy the weights across:

```c
mlp_copy_params(play, train);
```

Hold a lock around the copy and around each use of `play`. [`examples/3ds-gesture/main.c`](examples/3ds-gesture/main.c) has the training thread, both graphs, and the lock. It copies every 25 steps.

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

The weight file holds only the weights, so the 3DS program must build the same network. `export` prints the C that builds it:

```c
int x = mlp_input(g, 1, 784);
int h1 = mlp_relu(g, mlp_dense(g, x, 128));
int out = mlp_dense(g, h1, 10);
```

Then `mlp_load(g, "net.mlp3")` fills in the weights. Change the `1` in `mlp_input` to the number of samples you want to run at once.

`export` handles `Linear`, `ReLU`, `LeakyReLU` with the default slope, `Sigmoid`, `Tanh`, and `Softmax`. It skips `Dropout`, `Identity`, and `Flatten`, and stops with an error that names any other layer. A model trained with `nn.CrossEntropyLoss` ends at its last `Linear`, so the C network gives scores, not probabilities. `mlp_argmax` picks the same answer either way.

For Keras, pass the weights to `write_mlp3(path, params)`. The comment at the top of [`tools/export_mlp3.py`](tools/export_mlp3.py) shows the one line of Python that builds `params` from a Keras model. `write_mlp3` doesn't print C, so write the matching network yourself.

`make test-export` exports a PyTorch model and a Keras model, and loads each one in C. It checks that the C network gives the same outputs as the Python model. It needs numpy, torch, and keras.

### Build the weights into the program

Put the weight file in the template's `data/` folder with a `.bin` extension, such as `data/net.bin`. The template turns it into `net_bin` and `net_bin_size`, declared in `net_bin.h`:

```c
#include "net_bin.h"

mlp_load_mem(g, net_bin, net_bin_size);
```

The program then needs no romfs and no SD card access for its weights. [`examples/3ds-embedded/main.c`](examples/3ds-embedded/main.c) loads its weights this way. To keep weights the player trained, write them to a buffer with `mlp_save_mem` and store the buffer in your save data.

## Leave out the training code

If your program only runs a network and never trains it, add a line under the template's other `CFLAGS` lines:

```make
CFLAGS	+=	-DMLP3DS_NO_TRAINING
```

With the installed library, link `-lmlp3ds-infer` instead of `-lmlp3ds`, and keep the `CFLAGS` line.

Graphs then keep no gradients and no optimizer state. Their memory drops to about a quarter. The library's code shrinks from 9.3 KB to 6.7 KB. `mlp_backward`, `mlp_sgd`, `mlp_adam`, and `mlp_grad` are left out, so a call to one fails to build. CI builds `examples/3ds-embedded` this way.

## Speed and memory on an Old 3DS

[`tools/bench-3ds`](tools/bench-3ds/main.c) measured these numbers on an Old 3DS, which has a 268 MHz ARM11 with no NEON. The program runs on one core. A frame at 60 fps takes 16.7 ms.

| Network | Run one sample | Train on 16 samples | Memory to run | Memory to train |
|---|---|---|---|---|
| XOR 2-8-2 | 0.009 ms | 0.30 ms | 1.2 KB | 5.3 KB |
| Gestures 60-32-3 | 0.082 ms | 4.0 ms | 9.6 KB | 50 KB |
| Digits 784-128-10 | 5.2 ms | 152 ms | 403 KB | 1,692 KB |

A gesture-sized network runs one sample in half a percent of a frame. One training step takes a quarter of a frame. A thread below the main loop's priority can train the network between frames, as `examples/3ds-gesture` does.

Each time is the median of 7 rounds, and a training step is forward, backward, and Adam. Memory to run is `mlp_bytes` of a one-sample graph built with `-DMLP3DS_NO_TRAINING`. The bench also trains, so it prints the larger figure for a training build.

The bench's inputs are random, so none are zero. Real inputs with zeros run faster, because the matrix multiply skips multiplications by zero. A drawn digit has 150 nonzero pixels out of 784 on average, and the digit app runs one in 1.23 ms. Trained on the console, the digit network reaches 94.6% test accuracy after 1 epoch and 97.4% after 3, at about 270 digits a second.

The New 3DS has not been measured yet.

## Example apps

Each example shows one thing a 3DS program can do with the library:

| Example | What it shows | Build |
|---|---|---|
| [`examples/3ds-gesture`](examples/3ds-gesture) | Learns gestures from the gyroscope while it runs | `make -C examples/3ds-gesture` |
| [`examples/3ds-digits`](examples/3ds-digits) | Recognizes drawn digits, and learns from your corrections | `make -C examples/3ds-digits` |
| [`examples/3ds-xor`](examples/3ds-xor/main.c) | The smallest 3DS program that trains | through the template |
| [`examples/3ds-embedded`](examples/3ds-embedded/main.c) | Weights built into the program, with no training code | through the template |
| [`examples/xor.c`](examples/xor.c) | The example above, on a PC | `make test` |
| [`tools/bench-3ds`](tools/bench-3ds/main.c) | The speed and memory table | through the template |

### Gestures

Pick a gesture with the D-pad. Hold A, do the gesture, and let go of A. After two examples of each gesture, the console starts training. The video above used five examples of each. To test a motion, hold B, do the motion, and let go of B.

| Button | Action |
|---|---|
| D-pad left and right | Pick the gesture to teach |
| A, held | Record an example of that gesture |
| B, held | Record a motion and recognize it |
| START | Quit |

The app answers "Not one I know" when a motion's distance to every recorded example of the picked gesture is above 1.0. To tell a gesture apart from a similar motion, record a few more examples of that gesture.

The gesture code in [`gesture.c`](examples/3ds-gesture/gesture.c) has no 3DS calls, so it builds on a PC. `make test` trains it on generated gyroscope recordings, and checks that it rejects motions it was never taught.

### Digits

<p align="center">
  <img src="media/training.gif" width="300" alt="Training from scratch on MNIST on an Old 3DS, with the loss falling">
</p>
<p align="center"><em>Training a new network on 55,000 MNIST digits on an Old 3DS, 13 minutes sped up 50 times.</em></p>

Draw a digit on the touchscreen. If the app gets it wrong, tap the correct digit key under the canvas. The app then takes 10 Adam steps on your drawing mixed with MNIST digits. The MNIST digits keep its accuracy on the other digits. It saves the new weights to `sdmc:/3ds/mlp3ds/`.

| Button | Action |
|---|---|
| Touchscreen | Draw. Tap a digit key to teach it |
| B | Clear the canvas |
| X | Train a new network from scratch, or stop |
| Y | Go back to the shipped weights |
| SELECT | Benchmark this console |
| START | Quit |

`mlp3ds.3dsx` is about 55 MB, because MNIST is bundled so the console can train. The PC trainer and the 3DS app share the network definition and the drawing rasterizer in [`digits.c`](examples/3ds-digits/digits.c). The shipped weights were trained on a PC with [`train_mnist.c`](examples/3ds-digits/train_mnist.c), and the app loads them unchanged.

## How it works

You build the network once as a graph of nodes, then run it as many times as you like. Each builder, such as `mlp_relu`, adds a node to the graph and returns the node's id as an `int`. `mlp_dense` adds four nodes: the weights, the bias, a matrix multiply, and an add. It returns the add. A node can read only nodes built before it, so the build order is also the run order. `mlp_forward(g, node)` runs every node up to `node` in build order. `mlp_backward(g, loss)` runs them in reverse and fills in every gradient.

Every value is a matrix of floats with one sample per row. `mlp_input(g, 32, 784)` holds up to 32 samples of 784 numbers. `mlp_set_batch(g, n)` makes the whole graph use only the first `n` rows. The digit app trains its graph on 32 digits at a time, and uses the same graph to run a single drawing.

The library allocates all memory while you build. Forward, backward, and the optimizers never allocate, so a graph that builds can train without running out of memory.

When a call fails, for example on mismatched shapes or with no memory left, the graph keeps the first error message. Later builders, forward and backward passes, and optimizer steps then do nothing. Check `mlp_error(g)` once after building instead of after every call.

Starting weights come from a xorshift generator seeded by `mlp_new`, so the same seed always gives the same starting weights.

## API

The whole API is in [`include/mlp3ds.h`](include/mlp3ds.h), in the order of the table below. `MLP3DS_VERSION` holds the version as a string, and `MLP3DS_VERSION_MAJOR`, `_MINOR`, and `_PATCH` hold it as numbers.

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
| `mlp_param(g, rows, cols)` | A matrix that training updates, starting at zero. `mlp_dense` is built from this and the next two |
| `mlp_matmul(g, a, b)` | `a b` |
| `mlp_add_bias(g, x, b)` | `x + b`, with `b` a 1 x cols row added to every row |
| `mlp_set_batch(g, rows)` | Use the first `rows` rows of every input |
| `mlp_forward(g, node)` | Run every node up to and including `node` |
| `mlp_data(g, node)` | A pointer to a node's values, row after row |
| `mlp_rows(g, node)`, `mlp_cols(g, node)` | A node's row count after `mlp_set_batch`, and its column count |
| `mlp_argmax(g, node, row)` | The column of a row's largest value, which is the answer a softmax picked |
| `mlp_backward(g, loss)` | Fill the gradients of every node up to `loss` |
| `mlp_adam(g, lr)` | One Adam step, with β1 0.9 and β2 0.999 |
| `mlp_sgd(g, lr, momentum)` | One SGD step with momentum |
| `mlp_grad(g, node)` | A pointer to a node's gradients |
| `mlp_save(g, path)`, `mlp_load(g, path)` | Write or read every parameter. A failed load leaves the graph unchanged |
| `mlp_save_size(g)` | The bytes a save takes |
| `mlp_save_mem(g, buf, size)`, `mlp_load_mem(g, data, size)` | `mlp_save` and `mlp_load`, to and from memory |
| `mlp_copy_params(dst, src)` | Copy every parameter into another graph built the same way. A failed copy leaves `dst` unchanged |
| `mlp_bytes(g)` | The memory the graph holds |

`mlp_backward`, `mlp_adam`, `mlp_sgd`, and `mlp_grad` are left out of a build with `-DMLP3DS_NO_TRAINING`.

A weight file starts with `MLP3`, a version number, and the parameter count. Each parameter follows as its row count, column count, and float32 values, in the machine's byte order. x86, ARM, and the 3DS are all little-endian, so a file saved on one loads on the others. Loading checks every shape against the graph before it changes any weight.

## Build and test

The library and its tests need a C99 compiler and `make`. The digit tests need MNIST, so fetch it first:

```sh
./tools/fetch_mnist.sh                         # MNIST into data/
make test                                      # unit tests and gradient checks, with ASan and UBSan
./build/train_mnist data out.mlp3 5 1          # train the digit network on a PC: epochs, seed
```

The 3DS apps need [devkitPro](https://devkitpro.org/wiki/Getting_Started) with `3ds-dev` installed. Build one app with `make -C`, or build both apps and the library into `build/release/` with `make release-3ds`:

```sh
make -C examples/3ds-gesture
make -C examples/3ds-digits                    # needs tools/fetch_mnist.sh first
make release-3ds
```

## Add an op

This section is for changing the library itself. Each op is a row in the `mlp__ops` table at the bottom of `src/mlp_ops.c`. Wrap each backward function in `TRAINING_ONLY(...)`, so a build with `-DMLP3DS_NO_TRAINING` leaves it out.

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

3. Add a builder next to the others. Then add a row in `mlp__ops` that points at the shared kernels:

   ```c
   int mlp_sigmoid(mlp_graph *g, int x)    { return activation(g, OP_SIGMOID, x); }
   ```

   ```c
       [OP_SIGMOID]      = { 1, activation_forward, TRAINING_ONLY(activation_backward) },
   ```

4. Declare the builder in `include/mlp3ds.h`. Add it to the `activations` list in `tests/test.c`, and add its expected values to `test_activation_values`. The tests then check its gradient, and check that it learns XOR.
5. Add the derivative's name to `TRAINING_CODE` in the `Makefile`. `make test` then checks that a build with `-DMLP3DS_NO_TRAINING` leaves it out.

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

3. Write the forward and backward kernels. Forward fills `n->val` for `n->rows` rows. Backward adds into its inputs' gradients with `+=`, because a node can be the input of more than one other node. A node made by `mlp_input` has no gradient, so check for `NULL` before writing to it.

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

4. Add a row to `mlp__ops`, with the backward in `TRAINING_ONLY(...)`. When the output has one row per input row, set `rowwise` to 1. The output's row count then follows `mlp_set_batch`.
5. Declare the builder in `include/mlp3ds.h`. Add a gradient check to `tests/test.c` like `test_grad_add_bias`. The check compares your backward against finite differences.
6. Add the backward's name to `TRAINING_CODE` in the `Makefile`.

New optimizers go in `src/mlp_optim.c` and loop over the `OP_PARAM` nodes.

## Credits

mlp3ds uses work by these people and projects:

- MNIST by Yann LeCun, Corinna Cortes, and Christopher Burges. It is distributed under the Creative Commons Attribution-Share Alike 3.0 license. MNIST is bundled in `mlp3ds.3dsx`, and the shipped weights in `examples/3ds-digits/romfs/digits.mlp3` were trained on it.
- [devkitPro](https://devkitpro.org), whose devkitARM, libctru, citro2d, and citro3d build the example apps.
- [3ds-recorder](https://github.com/BolgarMaxym97/3ds-recorder), which recorded the digit GIFs on a real Old 3DS.

## License

The code is MIT. MNIST and the weights trained on it keep MNIST's license, above.
