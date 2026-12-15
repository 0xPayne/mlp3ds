# mlp3ds

[![CI](https://github.com/0xPayne/mlp3ds/actions/workflows/ci.yml/badge.svg)](https://github.com/0xPayne/mlp3ds/actions/workflows/ci.yml)

A small neural network library in C99 that runs and trains on the Nintendo 3DS.

It has dense layers, ReLU, leaky ReLU, sigmoid, tanh, softmax, cross-entropy, reverse-mode automatic differentiation, SGD, Adam and a weight file format. It needs only the C standard library and `libm`. The whole library is about 920 lines in six files.

You can use it in any 3DS homebrew program, or anywhere else a C99 compiler runs. Train a network on the console, or train it on a PC in PyTorch or Keras and [load the weights on the 3DS](#training-on-a-pc). The digit recognizer below is a demo app built on the library. It is not part of the library.

<p align="center">
  <img src="media/classify.gif" width="300" alt="Drawing digits on the touchscreen of an Old 3DS and reading them">
  <img src="media/training.gif" width="300" alt="Training from scratch on MNIST on an Old 3DS, with the loss falling">
</p>
<p align="center"><em>The demo on an Old 3DS. On the left it reads digits drawn on the touchscreen. On the right it trains a fresh network on 55,000 MNIST digits, 13 minutes sped up 50 times.</em></p>

## Example

This is [`examples/xor.c`](examples/xor.c). `make test` builds it, runs it and checks that it learns XOR.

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

## Adding it to a 3DS project

Copy two folders into a project made from the devkitPro 3DS template:

- `include/mlp3ds.h` goes in the project's `include/`.
- `src/` goes in as `source/mlp3ds/`.

Then add the folder to `SOURCES` in the template Makefile:

```make
SOURCES := source source/mlp3ds
```

The template already links `-lm`, and there is nothing to configure. Every library file starts with `mlp_`, so none clashes with your own file names.

You can also install it as a library, like devkitPro's portlibs. Each [release](../../releases) has `mlp3ds-3ds.tar.gz`. Unpack it into `$DEVKITPRO/portlibs/3ds`, or run `make install-3ds` in a clone. Then change two lines of the template Makefile:

```make
LIBS	:= -lmlp3ds -lctru -lm
LIBDIRS	:= $(PORTLIBS) $(CTRULIB)
```

CI builds the examples both ways.

[`examples/3ds-gesture`](examples/3ds-gesture) learns gestures on the console. Hold A and move the console to teach it, then hold B to test it. It trains on a thread below the main loop's priority, so drawing never waits for training, and copies the weights into the graph it plays with using `mlp_copy_params`. A recording that is far from every example you taught gets "not one I know", because the network's probabilities alone always pick one of the gestures. The gesture code is plain C, and `make test` trains it on made-up gyroscope recordings.

[`examples/3ds-xor/main.c`](examples/3ds-xor/main.c) is a complete 3DS program set up this way. It trains a 2-8-2 network on XOR for 500 Adam steps and prints the result. On an Old 3DS the training takes 71 ms. CI follows the steps above on a fresh copy of the template and builds the program with [`tools/check_3ds_template.sh`](tools/check_3ds_template.sh).

To build weights into the program instead of reading a file, put the weight file in the template's `data/` folder with a `.bin` extension, such as `data/net.bin`. The template turns it into `net_bin` and `net_bin_size`, declared in `net_bin.h`:

```c
#include "net_bin.h"

mlp_load_mem(g, net_bin, net_bin_size);
```

[`examples/3ds-embedded/main.c`](examples/3ds-embedded/main.c) does this with the XOR weights from `examples/xor.c`, and CI builds it the same way. `mlp_save_mem` writes the weights to a buffer, for a save data archive.

If the program only runs a network and never trains it, add a line under the template's other `CFLAGS` lines:

```make
CFLAGS	+=	-DMLP3DS_NO_TRAINING
```

With the installed library, link `-lmlp3ds-infer` instead of `-lmlp3ds` and keep the `CFLAGS` line.

Graphs then keep no gradients and no optimizer state. The demo's 784-128-10 network reading one drawing takes 403 KB instead of 1,597 KB, as `mlp_bytes` reports. The library's code shrinks from 8.6 KB to 6.0 KB. `mlp_backward`, `mlp_sgd`, `mlp_adam` and `mlp_grad` are left out, so calling one fails to build. CI builds `examples/3ds-embedded` this way.

The header works from C++ as well as C. On a PC, compile `src/*.c` with your program and pass `-Iinclude`.

## Training on a PC

Most networks are easier to train on a PC. [`tools/export_mlp3.py`](tools/export_mlp3.py) writes a PyTorch `nn.Sequential` as a weight file the 3DS can load. It needs numpy.

```python
import sys
sys.path.insert(0, "path/to/mlp3ds/tools")
from export_mlp3 import export

model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
# ... train it ...
export(model, "net.mlp3")
```

The weight file holds only the weights, so the 3DS program must build the same graph. `export` prints the C that does:

```c
int x = mlp_input(g, 1, 784);
int h1 = mlp_relu(g, mlp_dense(g, x, 128));
int out = mlp_dense(g, h1, 10);
```

Then `mlp_load(g, "net.mlp3")` fills in the weights. Change the `1` in `mlp_input` to the number of samples you want to run at once.

It exports `Linear`, `ReLU`, `LeakyReLU` with the default slope, `Sigmoid`, `Tanh` and `Softmax(dim=1)`, and skips `Dropout`, `Identity` and `Flatten`. Any other layer stops the export with an error that names it. For other libraries, pass the weight matrices to `write_mlp3(path, params)` in build order: each dense layer's weights as inputs x units, then its bias as 1 x units. The comment at the top of the file shows this for Keras. `write_mlp3` doesn't print C, so write the matching graph yourself.

`make test-export` exports a PyTorch model and a Keras model, loads each in C and checks that C gives the same outputs. It needs numpy, torch and keras.

## How it works

You build the network once, then run it as many times as you like. Each builder, such as `mlp_relu`, adds a node to the graph and returns its id as an `int`. `mlp_dense` adds four nodes (weights, bias, matmul and add) and returns the add. A node can only read nodes built before it, so the build order is also the run order. `mlp_forward(g, node)` runs every node up to `node` in build order. `mlp_backward(g, loss)` runs them in reverse and fills in every gradient.

Every value is a matrix of floats with one sample per row. `mlp_input(g, 32, 784)` holds up to 32 samples of 784 numbers. `mlp_set_batch(g, n)` makes the whole graph use only the first `n` rows. The demo trains its graph on 32 digits at a time and uses the same graph to read a single drawing.

All memory is allocated while you build. Forward, backward and the optimizers never allocate, so a graph that builds can train without running out of memory.

When a call fails, for example on mismatched shapes or with no memory left, the graph keeps the first error message and every later call does nothing. Check `mlp_error(g)` once after building instead of after every call.

Starting weights come from a xorshift generator seeded by `mlp_new`, so the same seed always gives the same starting weights.

## API

All of it is in [`include/mlp3ds.h`](include/mlp3ds.h). `MLP3DS_VERSION` holds the version as a string, and `MLP3DS_VERSION_MAJOR`, `_MINOR` and `_PATCH` hold it as numbers. `mlp_backward`, `mlp_sgd`, `mlp_adam` and `mlp_grad` are left out of an inference build.

| Function | What it does |
|---|---|
| `mlp_new(seed)`, `mlp_free(g)` | Create and free a graph |
| `mlp_error(g)` | The first error message, or `NULL` |
| `mlp_input(g, rows, cols)` | A tensor you fill before each forward pass |
| `mlp_param(g, rows, cols)` | A trained tensor, starting at zero |
| `mlp_matmul(g, a, b)` | `a b` |
| `mlp_add_bias(g, x, b)` | `x + b`, with `b` a 1 x cols row added to every row |
| `mlp_relu(g, x)` | `max(x, 0)` |
| `mlp_leaky_relu(g, x)` | `x` when positive, `0.01 x` otherwise |
| `mlp_sigmoid(g, x)` | `1 / (1 + e^-x)` |
| `mlp_tanh(g, x)` | `tanh(x)` |
| `mlp_softmax(g, x)` | Softmax over each row |
| `mlp_softmax_xent(g, logits, labels)` | Mean cross-entropy of `softmax(logits)` against one-hot labels. A 1x1 loss |
| `mlp_dense(g, x, units)` | `x W + b`, with `W` initialized He-uniform |
| `mlp_set_batch(g, rows)` | Use the first `rows` rows of every input |
| `mlp_forward(g, node)` | Evaluate every node up to and including `node` |
| `mlp_backward(g, loss)` | Fill the gradients of every node up to `loss` |
| `mlp_sgd(g, lr, momentum)` | One SGD step with momentum |
| `mlp_adam(g, lr)` | One Adam step (β1 0.9, β2 0.999) |
| `mlp_save(g, path)`, `mlp_load(g, path)` | Write or read every param. A failed load leaves the graph unchanged |
| `mlp_save_mem(g, buf, size)`, `mlp_load_mem(g, data, size)` | The same, to and from memory |
| `mlp_save_size(g)` | The bytes a save takes |
| `mlp_copy_params(dst, src)` | Copy every param from one graph into another with the same params, such as from a graph that trains into one that plays. A failed copy leaves `dst` unchanged |
| `mlp_data(g, node)`, `mlp_grad(g, node)` | Pointers to a node's values and gradients |
| `mlp_bytes(g)` | The memory the graph holds |
| `mlp_rows(g, node)`, `mlp_cols(g, node)` | A node's live rows and columns |
| `mlp_argmax(g, node, row)` | The column of a row's largest value: the predicted class of a softmax |

Weight files start with `MLP3` and a version number, then the param count. Each param follows as rows, cols and float32 data, in the machine's byte order. x86, ARM and the 3DS are all little-endian, so a file saved on one loads on the others. Loading checks every shape against the graph before it changes any weight.

## On an Old 3DS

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

The New 3DS has not been tested yet. Its faster CPU and larger memory should help, but there are no numbers for it.

## Adding an op

Each op is a row in the `mlp__ops` table at the bottom of `src/mlp_ops.c`.

### An activation

An activation applies one function to each number. Adding one takes four steps:

1. Add `OP_YOURS` to the `mlp_op` enum in `src/mlp_internal.h`.
2. In `src/mlp_ops.c`, write the function and its derivative, with the derivative written in terms of the output `y`. Add both to the `activations` table. Sigmoid looks like this:

   ```c
   static float sigmoid(float x)       { return 1.0f / (1.0f + expf(-x)); }
   static float sigmoid_df(float y)    { return y * (1.0f - y); }
   ```

3. Add a builder next to the others, and a row in `mlp__ops` that points at the shared kernels:

   ```c
   int mlp_sigmoid(mlp_graph *g, int x)    { return activation(g, OP_SIGMOID, x); }
   ```

   ```c
       [OP_SIGMOID]      = { 1, activation_forward, activation_backward },
   ```

4. Declare the builder in `include/mlp3ds.h` and add it to the `activations` list in `tests/test.c`. The tests then check its gradient and that it can learn XOR. Add its expected values to `test_activation_values`.

### Any other op

Any other op takes five steps in four files. `add_bias` is a short one to copy.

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

3. Write the forward and backward kernels. Forward fills `n->val` for `n->rows` rows. Backward adds into the grads of its inputs with `+=`, because a node can feed more than one consumer. A graph input has no grad (`NULL`), so check before writing to it.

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

4. Add a row to `mlp__ops`. Set `rowwise` to 1 when the output has one row per input row. The output's row count then follows `mlp_set_batch`.
5. Declare the builder in `include/mlp3ds.h`, and add a gradient check to `tests/test.c` like `test_grad_add_bias`. The check compares your backward against finite differences.

New optimizers go in `src/mlp_optim.c` and loop over the `OP_PARAM` nodes.

## The demo

`examples/3ds-digits/` is a 3DS app that reads digits drawn on the touchscreen. If it reads one wrong, tap the right digit under the canvas. It takes 10 Adam steps on your drawing, mixed with MNIST digits so it doesn't forget the rest, and saves the new weights to `sdmc:/3ds/mlp3ds/`.

| Button | Action |
|---|---|
| Touchscreen | Draw. Tap a digit key to teach it |
| B | Clear the canvas |
| X | Train a new network from scratch, or stop |
| Y | Go back to the shipped weights |
| SELECT | Benchmark this console |
| START | Quit |

To install it, download `mlp3ds.3dsx` from the [releases](../../releases), put it in `sdmc:/3ds/`, and open it from the Homebrew Launcher. It is about 55 MB, because MNIST is bundled so the console can train.

The PC and the console share the network definition and the drawing rasterizer in `examples/3ds-digits/digits.c`. The shipped weights were trained on a PC with `examples/3ds-digits/train_mnist.c`, and the 3DS loads them unchanged.

## Building

The library and tests need a C99 compiler and `make`:

```sh
./tools/fetch_mnist.sh                         # MNIST into data/, for the digit tests
make test                                      # unit tests and gradient checks, with ASan and UBSan
./build/train_mnist data out.mlp3 5 1          # train the demo network on a PC: epochs, seed
```

The 3DS app needs [devkitPro](https://devkitpro.org/wiki/Getting_Started) with `3ds-dev` installed:

```sh
make -C examples/3ds-digits
```

## Credits

- MNIST by Yann LeCun, Corinna Cortes and Christopher Burges. It is distributed under the Creative Commons Attribution-Share Alike 3.0 license. MNIST is bundled in the release `.3dsx`, and the shipped weights in `examples/3ds-digits/romfs/digits.mlp3` were trained on it.
- [devkitPro](https://devkitpro.org), whose devkitARM, libctru, citro2d and citro3d build the demo app.
- [3ds-recorder](https://github.com/BolgarMaxym97/3ds-recorder), which recorded the demo GIFs on a real Old 3DS.

## License

The code is MIT. MNIST and the weights trained on it keep MNIST's license, above.
