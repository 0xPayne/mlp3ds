---
title: "What is mlp3ds"
description: "What mlp3ds does, what it runs on, and whether it fits your homebrew project."
---

This page explains what a neural network is and what mlp3ds does with one on a 3DS. By the end of Get started, a network trains on your console and gives the right answers.

## A neural network is a function you train

A neural network takes a fixed number of floats and gives back a score for each answer you defined. The gesture app gives its network 60 gyroscope readings and gets back 3 scores, one for Nod, one for Shake, and one for Steer. The answer with the highest score is the network's answer.

Inside, the network is a few matrix multiplies and additions. The numbers in those matrices are its weights. A new network starts with random weights, so its answers are random too.

Training sets the weights. You show the network samples with the right answer, such as five recordings of a Nod labeled Nod. Each training step changes the weights a little, so the scores move toward the right answers. After enough steps, the network gives the right answer for the samples it trained on, and for new input that looks like them. The XOR network on the next pages takes 500 steps.

Running a trained network on new input is called inference. Your game runs the network each time it needs an answer.

## What mlp3ds does on a 3DS

mlp3ds is a C99 library you compile into your 3DS program. It needs only the C standard library and `libm`. With it, your program can do these things:

- Build a network in C with a few function calls.
- Train it on the console, from samples the player gives, while your game runs.
- Run it on new input. On an Old 3DS, the gesture app's network runs one sample in 0.082 ms, half a percent of a frame.
- Load weights you trained on a PC with PyTorch or Keras.

The gesture, digit, and paddle apps are examples. Your program decides what goes in and what the answers mean.

## What it does not do

Know these limits before you pick mlp3ds:

- It builds one kind of network, the multilayer perceptron. Each layer is a matrix multiply followed by a simple function, such as `max(x, 0)`. It has no convolution layers and no recurrent layers.
- It runs on one CPU core.
- A network always picks one of its answers, even for input it never trained on. To answer "none of these", your program compares the input with the samples the network trained on. [Feed it your own input](/mlp3ds/technical/your-own-input/) shows how the gesture app does this.

## What Get started walks through

1. [Requirements](/mlp3ds/get-started/requirements/) lists the tools you need.
2. [Installation](/mlp3ds/get-started/installation/) adds mlp3ds to a 3DS project and checks that it builds on your PC.
3. [Your first network](/mlp3ds/get-started/first-network/) trains a network on your PC to compute XOR, the exclusive or of two bits. It takes 2 floats and picks 1 of 2 answers.
4. [Run it on your 3DS](/mlp3ds/get-started/run-on-3ds/) trains the same network on the console.
5. [Running inference](/mlp3ds/get-started/running-inference/) gives a trained network an input and reads its answer.
6. [Training a network](/mlp3ds/get-started/training/) trains a network on your own data.

## Next steps

Check that you have the tools in [Requirements](/mlp3ds/get-started/requirements/).
