---
title: "Requirements"
description: "The tools, hardware and skills you need before you start."
---

This page lists what you need before you install mlp3ds. If you already build 3DS homebrew, you have most of it.

## For the 3DS

- [devkitPro](https://devkitpro.org/wiki/Getting_Started) with the `3ds-dev` group installed. You should be able to build the devkitPro 3DS template into a `.3dsx`.
- A 3DS that opens the Homebrew Launcher, and a way to copy files to its SD card.

## For your PC

- A C99 compiler, such as `gcc` or `clang`, and `make`. Your first network runs on your PC before it runs on the console.
- `git`, to download the source.

## Only to train with PyTorch or Keras

- Python 3 with numpy, and PyTorch or Keras. `tools/export_mlp3.py` uses them to turn a network you trained in Python into a weight file. Skip this if your network trains on the console or in C.

## What you don't need

- Any knowledge of neural networks. Get started explains each idea when it first comes up.
- Any other library. mlp3ds uses only the C standard library and `libm`, and devkitPro has both.

## Next steps

Add mlp3ds to a project in [Installation](/mlp3ds/get-started/installation/).
