# mlp3ds plan

Goal: a dependency-free C99 neural network library with reverse-mode autodiff. It builds on a desktop and on the Nintendo 3DS. The demo is a 3DS app where you draw a digit on the touchscreen and the network classifies it. You can also correct a wrong answer and fine-tune the network on the device.

## What changes

The repo goes from empty to four parts.

- `src/`, `include/mlp3ds.h` hold the core library. It uses only `<stdlib.h>`, `<string.h>`, `<math.h>`, `<stdio.h>` and `<stdint.h>`. Nothing in it knows about the 3DS.
- `tools/` holds host programs. They load MNIST, train, export weights and check gradients.
- `demo3ds/` holds the 3DS app. It is the only code that links libctru and citro2d.
- `tests/` holds host tests. CI runs them on Linux with `-fsanitize=address,undefined`.

## Prior art and positioning

- [KANN](https://github.com/attractivechaos/kann) is the closest existing project. It is standalone C with a computational graph, autodiff, MLP, CNN and RNN support. It does not target the 3DS. Its design shows that a static-graph approach in C works, and the plan follows that approach.
- [tinn](https://github.com/glouw/tinn), [genann](https://github.com/codeplea/genann) and [Bikebrainz/NeuralNetwork](https://github.com/Bikebrainz/NeuralNetwork) are fixed-architecture MLPs without autodiff.
- [micrograd.c](https://github.com/rssndr/micrograd.c) does scalar autodiff. It is far too slow for MNIST on a 268 MHz CPU.
- [Benchncnn-3DS](https://github.com/Deepdive543443/Benchncnn-3DS) and Detkit3DS run NCNN inference on the 3DS. They are C++, inference only, and depend on NCNN.
- I found no 3DS project that trains a network on the device.

The library is not new on its own. KANN already covers it on desktop. The new part is the pairing: a readable autodiff core small enough to study, running on a handheld, with on-device training you can watch. That pairing is what makes the repo worth starring. The README should lead with a GIF of drawing a digit, getting it wrong, correcting it twice, and getting it right.

## Hardware constraints

| Item | Old 3DS | New 3DS |
| --- | --- | --- |
| CPU available to apps | 1 ARM11 core, 268 MHz | 2 to 3 ARM11 cores, 804 MHz |
| Float unit | VFPv2, no NEON | VFPv2, no NEON |
| App memory | about 64 MB | about 124 MB |
| Touchscreen | 320 x 240 resistive | same |

Sources are [3dbrew Hardware](https://3dbrew.org/wiki/Hardware) and the [Benchncnn-3DS README](https://github.com/Deepdive543443/Benchncnn-3DS).

Cost estimate for a 784-128-10 network, inferred and not measured:

- A forward pass is about 102k multiply-adds. Inference takes well under 10 ms on an Old 3DS.
- One training step costs about 3 times the forward pass, so about 305k multiply-adds per sample.
- I guess scalar VFP code reaches 50 to 100 million multiply-adds per second on an Old 3DS. At that rate, one full MNIST epoch takes 3 to 6 minutes on an Old 3DS, and about a third of that on a New 3DS.
- Fine-tuning on 20 user-drawn digits takes under a second.

Full MNIST is 47 MB as uint8, which does not fit next to the app on an Old 3DS. The default flow is to train on a desktop and ship the weights. On-device training from scratch uses a 10k-sample subset streamed from romfs. On-device fine-tuning uses samples the user draws.

## Core data shapes

Get these right first. The rest of the code follows from them.

```c
typedef struct {            /* a dense float tensor, row-major */
    float   *val;           /* values, owned by the arena */
    float   *grad;          /* NULL when the node needs no gradient */
    int32_t  shape[4];
    int32_t  ndim;
    int32_t  size;          /* product of shape, cached */
} mlp_tensor;

typedef enum {               /* one entry per op, indexes mlp_op_table */
    MLP_OP_INPUT, MLP_OP_PARAM, MLP_OP_MATMUL, MLP_OP_ADD_BIAS,
    MLP_OP_RELU, MLP_OP_SOFTMAX_XENT, /* later: CONV2D, MAXPOOL, ... */
    MLP_OP_COUNT
} mlp_op;

typedef struct {
    mlp_op     op;
    int32_t    in[2];       /* indices of input nodes, -1 when unused */
    mlp_tensor t;
} mlp_node;

typedef struct {
    mlp_node *nodes;        /* creation order is a valid topological order */
    int32_t   n_nodes;
    uint8_t  *arena;        /* one allocation for all tensors */
    size_t    arena_used, arena_cap;
} mlp_graph;

typedef struct {            /* one row per op: the only place op behavior lives */
    void (*forward)(mlp_graph *, mlp_node *);
    void (*backward)(mlp_graph *, mlp_node *);
    const char *name;
} mlp_op_def;
```

The design follows from these choices.

- The graph is static. You build it once for a fixed batch size. Forward walks `nodes` in order. Backward walks it in reverse. No allocation happens inside the training loop. That keeps behavior predictable on a 64 MB console and removes a whole class of leak bugs.
- Node creation order is the topological order, so the library never sorts.
- `mlp_op_table[MLP_OP_COUNT]` holds all op behavior. Adding a CNN later means adding enum entries and table rows. No `switch` appears anywhere else.
- Softmax and cross-entropy form one fused op. The fused gradient is `p - y`, which is numerically stable and cheap. A separate softmax op is only needed for inference output.
- Optimizers (SGD with momentum, then Adam) are plain functions over the list of `PARAM` nodes. They are not graph nodes.
- Weights save to a small binary format: magic `"MLP3"`, version, node count, then per-PARAM shape and float32 data in little-endian. The 3DS is little-endian, so loading is a single read.

Public API sketch:

```c
mlp_graph *mlp_graph_new(size_t arena_bytes);
int  mlp_input (mlp_graph *, int rows, int cols);
int  mlp_param (mlp_graph *, int rows, int cols);   /* trainable */
int  mlp_matmul(mlp_graph *, int a, int b);
int  mlp_add_bias(mlp_graph *, int x, int b);
int  mlp_relu  (mlp_graph *, int x);
int  mlp_softmax_xent(mlp_graph *, int logits, int labels);
void mlp_forward (mlp_graph *);
void mlp_backward(mlp_graph *, int loss);
void mlp_sgd_step(mlp_graph *, float lr, float momentum);
int  mlp_save(const mlp_graph *, FILE *);
int  mlp_load(mlp_graph *, FILE *);
/* convenience: builds input -> [dense -> relu]* -> dense -> softmax_xent */
int  mlp_build_mlp(mlp_graph *, int batch, const int *sizes, int n_layers);
```

Node handles are `int` indices, not pointers, so the node array can grow without invalidating handles.

## PRs in landing order

```
PR1 build + CI + tensor/arena
 └─ PR2 graph + ops + backward, gradient check
     ├─ PR3 optimizers + save/load + MNIST host trainer
     │   └─ PR5 3DS demo: draw + infer
     │       └─ PR6 on-device fine-tune + train-from-subset
     └─ PR4 matmul perf on ARM11            (independent of PR3)
PR7 README, GIF, release                    (after PR6)
```

PR3 and PR4 both branch from PR2 and touch different files. PR5 is the only PR that changes an interaction before PR6, and both PR5 and PR6 wait for operator review on hardware.

### PR1. Build, CI, tensor and arena

- [ ] Depends on: nothing.
- [ ] Files: `Makefile`, `include/mlp3ds.h`, `src/arena.c`, `src/tensor.c`, `tests/test_tensor.c`, `.github/workflows/ci.yml`.
- [ ] Change: arena allocator with 16-byte alignment, tensor creation, `make test` on host with `-std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined`.
- [ ] Result: `make test` passes. CI is green on Linux gcc and clang.
- [ ] Unit: arena returns aligned blocks and fails cleanly when full. Tensor size equals the product of its shape.
- [ ] Live: CI run on GitHub is green.
- [ ] Perf: none.

### PR2. Graph, ops, backward pass, gradient check

- [ ] Depends on: PR1.
- [ ] Files: `src/graph.c`, `src/ops.c`, `tools/gradcheck.c`, `tests/test_ops.c`.
- [ ] Change: the op table with forward and backward for MATMUL, ADD_BIAS, RELU and SOFTMAX_XENT. `mlp_forward`, `mlp_backward`, `mlp_build_mlp`.
- [ ] Result: a 2-layer network learns XOR on host.
- [ ] Unit: finite-difference gradient check on every op and on a full 3-layer network with random shapes, using double-precision reference math. Max relative error below 1e-3 in float32. The gradcheck tool is the lever. Every future op must pass it before merge.
- [ ] Live: `./tools/xor` prints loss falling below 0.01 within 2000 steps and all four XOR outputs correct.
- [ ] Perf: none yet.

### PR3. Optimizers, save and load, MNIST host trainer

- [ ] Depends on: PR2.
- [ ] Files: `src/optim.c`, `src/io.c`, `tools/train_mnist.c`, `tools/mnist.c`, `tests/test_io.c`.
- [ ] Change: SGD with momentum, Adam, Xavier/He init with a seeded xorshift RNG (no `rand()`, so results match across platforms), IDX file loader in the tool only, weight save and load.
- [ ] Result: `train_mnist` produces `mnist.mlp3`.
- [ ] Unit: save then load gives bit-identical forward outputs. Loading a file with a bad magic or wrong shape returns an error and leaves the graph unchanged.
- [ ] Live: 784-128-10 reaches at least 97% test accuracy within 5 epochs with a fixed seed. Two runs with the same seed give identical accuracy.
- [ ] Perf: record host seconds per epoch as the trunk baseline for PR4.

### PR4. Matmul speed on ARM11

- [ ] Depends on: PR2. Independent of PR3.
- [ ] Files: `src/ops.c` matmul kernel only, `tools/bench_matmul.c`.
- [ ] Change: cache-blocked matmul with a transposed-B path for backward, 4x4 register tiling, `-O3 -mfpu=vfp -mfloat-abi=hard`. Optional inline VFP vector mode is out of scope unless the plain kernel misses the bar.
- [ ] Result: same outputs as PR2's naive kernel within 1e-5.
- [ ] Unit: gradcheck from PR2 still passes.
- [ ] Live: `bench_matmul.3dsx` runs on hardware and prints multiply-adds per second for 64x784 by 784x128.
- [ ] Perf: baseline is the naive kernel on the same 3DS. Fail if the new kernel is less than 2x faster, or below 40 million multiply-adds per second on an Old 3DS.

### PR5. 3DS demo, draw and infer (review-gated)

- [ ] Depends on: PR3.
- [ ] Files: `demo3ds/` only.
- [ ] Change: touchscreen canvas, MNIST-style preprocessing, inference, bar chart of 10 class probabilities on the top screen. Weights load from romfs.
- [ ] Preprocessing matches MNIST: crop the stroke's bounding box, scale it to fit 20x20 keeping aspect ratio, place it in 28x28 centered on its center of mass, then blur the stroke slightly. Skipping this step is the most common reason hand-drawn digit demos fail.
- [ ] Result: draw a digit, see the prediction update when the stylus lifts.
- [ ] Unit: the host test feeds the preprocessing function a synthetic stroke and checks the center of mass lands within 1 pixel of (14, 14).
- [ ] Live: on hardware, draw each digit 0 to 9 five times. Pass if at least 45 of 50 are correct. Record the miss pattern.
- [ ] Perf: inference plus preprocessing under 16 ms on an Old 3DS, measured with `svcGetSystemTick`.
- [ ] Operator review on hardware before merge.

### PR6. On-device learning (review-gated)

- [ ] Depends on: PR5.
- [ ] Files: `demo3ds/`, plus `mlp_graph` batch resize if PR2 did not cover it.
- [ ] Change: press a digit button to label a wrong prediction. The app stores the sample and runs a few SGD steps mixing it with a replay buffer of 500 bundled MNIST samples, so the network does not forget the rest. A second mode trains from scratch on a 10k subset with a live loss curve.
- [ ] Result: the network learns your handwriting.
- [ ] Unit: on host, fine-tuning on 10 samples of one class raises that class's accuracy and drops overall test accuracy by less than 1 point.
- [ ] Live: on hardware, pick a digit the PR5 run missed most. Correct it 5 times. Pass if the next 10 attempts at that digit get at least 9 right.
- [ ] Perf: one fine-tune update under 500 ms on an Old 3DS. Report seconds per epoch on the 10k subset for Old and New 3DS.
- [ ] Operator review on hardware before merge.

### PR7. README and release

- [ ] Depends on: PR6.
- [ ] Files: `README.md`, `docs/`, `.github/workflows/release.yml`.
- [ ] Change: GIF of the PR6 live scenario, API reference, guide for adding an op, CI job that builds the `.3dsx` with the devkitPro Docker image and attaches it to a GitHub release.
- [ ] Live: download the release `.3dsx`, run it on a 3DS from the Homebrew Launcher.

## After v1

These go in only after v1 ships. Each new op is one enum entry, one table row, and a passing gradcheck.

- CONV2D (im2col plus the existing matmul) and MAXPOOL. A small CNN gets about 99% on MNIST and is still cheap enough for the 3DS.
- int8 quantized inference for a smaller, faster model.
- Using the second core with libctru threads to split matmul rows on New 3DS.

## Not in scope

- A dynamic, define-by-run graph. It needs per-step allocation and adds a lot of code for flexibility the 3DS gains nothing from.
- GPU compute. The PICA200 has no general compute path.
- Generic N-dimensional broadcasting. Ops take the shapes they need.

## Unproven

- VFP throughput on real hardware. Every 3DS timing above is a guess until PR4's benchmark runs.
- Whether 45 of 50 is reachable on touchscreen digits before fine-tuning. PR5 measures it.
- No devkitPro toolchain or 3DS is available in this session, so nothing here has run on the target.
