---
title: "Requirements"
description: "The tools and hardware you need before you start, and how to check each one."
---

Check each tool below before you install mlp3ds. If you already build 3DS homebrew, you have all of them. You don't need to know anything about neural networks. Get started explains each idea when it first comes up.

## For the 3DS

[devkitPro](https://devkitpro.org/wiki/Getting_Started), with the `3ds-dev` group installed. Check that its folder is set:

```sh
echo $DEVKITPRO
```

It prints the folder devkitPro is installed in. An empty line means devkitPro is not set up yet, so follow the devkitPro guide first. [Installation](/mlp3ds/get-started/installation/) builds the devkitPro 3DS template in Step 5, which checks the rest of devkitPro.

You also need a 3DS that opens the Homebrew Launcher, and a way to copy files to its SD card.

## For your PC

Your first network runs on your PC before it runs on the console. You need a C99 compiler, such as `gcc` or `clang`:

```sh
cc --version
```

It prints the compiler's name and version, such as `Apple clang version 21.0.0`.

You also need `git` to download the source:

```sh
git --version
```

It prints `git version` and a number, such as `git version 2.55.0`.

To train a network in Python and load it on the 3DS, you also need Python 3 with numpy, and PyTorch or Keras. [Train on a PC](/mlp3ds/technical/train-on-pc/) uses them.

## Next steps

Add mlp3ds to a project in [Installation](/mlp3ds/get-started/installation/).
