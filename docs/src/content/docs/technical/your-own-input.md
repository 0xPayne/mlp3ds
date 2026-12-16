---
title: "Feed it your own input"
description: "How to turn the gyroscope, the touchscreen or game state into numbers a network can read."
---

A network reads the same number of floats for every sample, and gives one score per answer. This guide turns 3DS input into those floats, sets up the answers, and adds an answer for "none of these".

## Step 1: Turn your input into a fixed number of floats

Two rules hold for every kind of input:

- **Every sample has the same number of floats.** The count is the second number you pass to `mlp_input`. Resample input that varies in length, such as a motion that lasts half a second or two seconds.
- **Every float is near 1.** Divide each reading by a number that brings it there, such as the size of the screen or the RMS of the recording.

Write one function that turns raw input into floats. Use it for the samples you train on and for the input you run the network on, so the two sets of floats match.

The three cases below cover the 3DS gyroscope, the touchscreen, and numbers from your game. Follow the one closest to your input.

### From the gyroscope

[`examples/3ds-gesture`](https://github.com/0xPayne/mlp3ds/tree/main/examples/3ds-gesture) records the gyroscope while the player holds a button, and turns each recording into 60 floats.

1. Call `HIDUSER_EnableGyroscope()` once at startup, and `HIDUSER_DisableGyroscope()` at exit.
2. Read the console's calibration. `HIDUSER_GetGyroscopeRawToDpsCoefficient` gives the raw units in one degree a second. The gesture app keeps 14.375 if the call fails:

   ```c
   float coefficient;
   if (R_SUCCEEDED(HIDUSER_GetGyroscopeRawToDpsCoefficient(&coefficient)) && coefficient > 0.0f)
       raw_per_dps = coefficient;
   ```

3. Each frame, read `hidGyroRead` and divide each axis by the calibration. You get the turning speed around x, y, and z in degrees a second:

   ```c
   angularRate r;
   hidGyroRead(&r);
   rec->rate[rec->frames][0] = r.x / raw_per_dps;
   rec->rate[rec->frames][1] = r.y / raw_per_dps;
   rec->rate[rec->frames][2] = r.z / raw_per_dps;
   rec->frames++;
   ```

   A recording holds up to 120 frames, which is 2 seconds at 60 frames a second.

4. Turn the recording into 60 floats with `gesture_features`. It writes them straight into the network's input:

   ```c
   gesture_features(e, mlp_data(net->g, net->x));
   ```

`gesture_features` in [`gesture.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-gesture/gesture.c) cuts off the still frames before and after the motion. It resamples the rest to 20 steps of 3 axes, which is 60 floats. Then it divides the 60 floats by their RMS, so a small turn and a large turn of the same shape give the same floats.

### From the touchscreen

[`examples/3ds-digits`](https://github.com/0xPayne/mlp3ds/tree/main/examples/3ds-digits) turns a drawing into a 28x28 image, which is 784 floats from 0 to 1.

1. Each frame the stylus is down, read `hidTouchRead` and keep the point. The third field marks the first point of a stroke:

   ```c
   digits_point p = { t.px, t.py, (down & KEY_TOUCH) != 0 };
   ```

2. Draw the points into 784 floats with `digits_rasterize`, copy them into the input, and run the network on one sample:

   ```c
   mlp_set_batch(a.g, 1);
   digits_rasterize(a.pts, a.n_pts, a.pixels);
   memcpy(mlp_data(a.g, a.net.x), a.pixels, sizeof a.pixels);
   mlp_forward(a.g, a.net.probs);
   ```

The network trained on MNIST, a set of handwritten digits, so `digits_rasterize` in [`digits.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-digits/digits.c) draws the strokes the way MNIST digits look. It fits the strokes in a 20x20 box, puts the center of the ink at the center of the 28x28 image, and smooths the edges.

### From game state

Divide each number by a size from your game, such as the height of the field. [`examples/3ds-paddle`](https://github.com/0xPayne/mlp3ds/tree/main/examples/3ds-paddle) reads 2 floats about the ball at the moment the player hits it:

```c
static void features(const paddle_ball *b, float f[2])
{
    f[0] = b->y / PADDLE_FIELD_H;
    f[1] = b->vy / b->vx * (PADDLE_CPU_X - b->x) / PADDLE_FIELD_H;
}
```

The first float is the height the ball starts from. The second is how far the ball would travel up or down on its way across if there were no walls. Both are divided by the field's height of 240 pixels, so both are near 1.

## Step 2: Give the network one output per answer

To have the network pick an answer, give it one output per answer. The gesture network has 3 outputs for 3 gestures, and the digit network has 10 for 10 digits. Each label is one-hot, with 1 for the right answer and 0 for the others. `mlp_argmax` gives the answer the network picked.

To have the network give a number instead, give it one output per number and train it with `mlp_mse`. The paddle network has 1 output, the height where the ball will arrive, divided by the field's height.

To choose the number of hidden units, see [Choosing a network size](/mlp3ds/technical/network-size/).

## Step 3: Answer "none of these"

A network always picks one of its answers, even for input unlike anything it trained on, because its scores add up to 1. To answer "none of these", keep the samples you trained on and measure how far new input is from them.

`gesture_distance` in [`gesture.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-gesture/gesture.c) compares the new input's floats with each trained sample of the gesture the network picked. It returns the RMS difference to the nearest one. The gesture app answers "Not one I know" when the distance is above 1.0:

```c
ui->distance = gesture_distance(shared.examples, shared.count, rec, ui->gesture);
ui->show = ui->distance > GESTURE_MAX_DISTANCE ? SHOW_UNKNOWN : SHOW_GESTURE;
```

The floats have an RMS of 1, so the distance is near 0 for another try at the same gesture. It is about 1.4 for a motion unlike any sample, and 2 for a gesture done backwards. For your own input, print the distances for samples you know are right and wrong, then pick the limit between them.

You can now turn 3DS input into floats for a network, and read back an answer or "none of these".

## Next steps

[Train while your game runs](/mlp3ds/technical/train-while-running/) shows how to train on those samples without dropping a frame.
