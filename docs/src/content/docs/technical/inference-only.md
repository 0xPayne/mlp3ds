---
title: "Leave out the training code"
description: "How to build mlp3ds without training to save code size and memory."
---

At the end of this guide, a program that only runs a network builds mlp3ds without its training code. Running a network is called inference. The program's graphs then keep no gradients and no optimizer state, so they take less memory.

## Step 1: Add the flag

Add a line under the other `CFLAGS` lines of the template Makefile:

```make
CFLAGS	+=	-DMLP3DS_NO_TRAINING
```

If you copied the library's source into your project, you are done.

## Step 2: Link the inference library

If you installed the library instead, link `-lmlp3ds-infer` in place of `-lmlp3ds`:

```make
LIBS	:= -lmlp3ds-infer -lctru -lm
```

Keep the `CFLAGS` line from step 1 as well.

## What you save

The flag cuts the memory of each graph, as `mlp_bytes` reports it, and the size of the library's code:

| What | With training | Without training |
|---|---|---|
| A one-sample digit network, 784-128-10 | 1,597 KB | 403 KB |
| The XOR network, 2-8-2 | 1.8 KB | 1.2 KB |
| The library's code | 9.8 KB | 7.1 KB |

The digit network drops to about a quarter. A small network saves less.

## What no longer builds

A call to any of these functions fails to build:

- `mlp_backward`
- `mlp_adam`
- `mlp_sgd`
- `mlp_grad`

Every other function still works, so you can build, run, save, and load a network. CI builds [`examples/3ds-embedded`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-embedded/main.c) this way, both from source and with `-lmlp3ds-infer`.

Your program now runs its network with the smallest build of mlp3ds.

## Next steps

[Speed and memory](/mlp3ds/technical/speed-and-memory/) shows how to measure what your own network costs.
