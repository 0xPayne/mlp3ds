---
title: "Leave out the training code"
description: "How to build mlp3ds without training to save code size and memory."
---

At the end of this guide, a program that only runs a network builds mlp3ds without its training code. Running a network is called inference. Each graph then keeps no gradients and no optimizer state, so it takes less memory.

Use this build only for a program that never calls `mlp_backward`, `mlp_adam`, `mlp_sgd`, or `mlp_grad`. A call to any of them fails to build. Every other function still works, so you can build, run, save, and load a network.

## Build without training

Follow the branch that matches how you added mlp3ds to your project.

### You copied the library's source

Add a line under the other `CFLAGS` lines of the template Makefile:

```make
CFLAGS	+=	-DMLP3DS_NO_TRAINING
```

### You installed the library

Add the flag under the other `CFLAGS` lines, and change `-lmlp3ds` to `-lmlp3ds-infer` in the `LIBS` line:

```make
CFLAGS	+=	-DMLP3DS_NO_TRAINING
LIBS	:= -lmlp3ds-infer -lctru -lm
```

CI builds [`examples/3ds-embedded`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-embedded/main.c) both ways.

A one-sample digit network then drops from 1,597 KB to 403 KB. [Speed and memory](/mlp3ds/technical/speed-and-memory/#why-training-needs-more-memory) explains the saving and gives it for other sizes.

Your program now runs its network with the smallest build of mlp3ds.

## Next steps

[Speed and memory](/mlp3ds/technical/speed-and-memory/) shows how to measure what your own network costs.
