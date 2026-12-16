---
title: "Requirements"
description: "What you need before you start, and how to check each one."
---

If you already build 3DS homebrew, you have everything on this page. You don't need to know anything about neural networks.

## A C compiler and git on your PC

Your first network runs on your PC before it runs on the console. [Installation](/mlp3ds/get-started/installation/) needs only these two tools. Check that you have a C compiler:

```sh
cc --version
```

It prints the compiler's name and version, such as `Apple clang version 21.0.0`. Then check `git`:

```sh
git --version
```

It prints a version, such as `git version 2.55.0`.

Training a network in PyTorch needs more. See [Train on a PC](/mlp3ds/technical/train-on-pc/).

## devkitPro with 3ds-dev

[Run it on your 3DS](/mlp3ds/get-started/run-on-3ds/) builds a 3DS program. Install [devkitPro](https://devkitpro.org/wiki/Getting_Started) with the `3ds-dev` group. Check that the 3DS library is there:

```sh
ls $DEVKITPRO/libctru/include/3ds.h
```

It prints the path of `3ds.h`. If it prints `No such file or directory`, follow the devkitPro guide first.

## A 3DS that runs homebrew

You need a 3DS that opens the Homebrew Launcher, and a way to copy files to its SD card. If your 3DS can't open the Homebrew Launcher yet, follow [3ds.hacks.guide](https://3ds.hacks.guide).

## Next steps

Download mlp3ds and run your first program in [Installation](/mlp3ds/get-started/installation/).
