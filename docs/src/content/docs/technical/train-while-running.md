---
title: "Train while your game runs"
description: "How to train a network on the console while the game keeps every frame."
---

At the end of this guide, your game trains a network on the console while it runs at 60 fps. [`examples/3ds-gesture`](https://github.com/0xPayne/mlp3ds/tree/main/examples/3ds-gesture) trains this way, and its slowest frame on an Old 3DS stays at 16.7 ms.

First, choose where training runs:

- **On a thread** below the main loop, when a training step takes a large part of a frame. Follow steps 1 to 6.
- **In the main loop**, when the network is small enough that a few training steps fit in every frame. Go to [Train in the main loop instead](#train-in-the-main-loop-instead).

On an Old 3DS, one training step on 16 samples takes 4.0 ms for a network with 60 inputs, 32 hidden units, and 3 outputs. It takes 152 ms for one with 784 inputs, 128 hidden units, and 10 outputs. A frame at 60 fps is 16.7 ms. [Speed and memory](/mlp3ds/technical/speed-and-memory/) has the full table.

## Step 1: Build the network twice

Build two graphs with the same layers. The training thread uses one, built for 16 samples at a time. The main loop runs the other, built for 1 sample. The gesture app calls them `train` and `infer`, and `BATCH` is 16:

```c
if (gesture_net_build(&train, BATCH, 1) || gesture_net_build(&infer, 1, 1))
    return "Could not build the networks.";
```

Later, `mlp_copy_params` copies the weights from `train` to `infer`. It needs both graphs to have the same weights in the same order. Their batch sizes can differ.

## Step 2: Start a training thread one step below the main loop

On the 3DS, a larger priority number is a lower priority. Read the main thread's priority, and start the training thread at that number plus 1:

```c
s32 prio = 0x30;
svcGetThreadPriority(&prio, CUR_THREAD_HANDLE);
worker = threadCreate(train_thread, NULL, 64 * 1024, prio + 1, -2, false);
if (!worker)
    return "Could not start the training thread.";
```

`prio` starts at `0x30` in case `svcGetThreadPriority` fails. The thread gets a 64 KB stack. It runs while the main loop waits for the screen, so it never delays a frame.

## Step 3: Hand new samples to the thread

Keep the samples in a struct that both threads share, with a `LightLock` to guard it and a `LightEvent` to wake the thread. Set them up once with `LightLock_Init(&shared.lock)` and `LightEvent_Init(&shared.wake, RESET_ONESHOT)`.

When the player adds a sample, add it under the lock, then signal the event:

```c
LightLock_Lock(&shared.lock);
if (shared.count < EXAMPLES_MAX) {
    shared.examples[shared.count++] = *rec;
    shared.generation++;
}
LightLock_Unlock(&shared.lock);
LightEvent_Signal(&shared.wake);
```

`generation` goes up with each new sample. When it changes during a round of training, the thread ends the round and starts a new one that includes the new sample.

## Step 4: Train, and copy the weights every 25 steps

The training thread waits for the event and copies the samples out under the lock. It then trains on its own copy, so it holds the lock only while it copies:

```c
static void train_thread(void *arg)
{
    (void)arg;
    uint32_t rng = 12345;
    for (;;) {
        LightEvent_Wait(&shared.wake);
        if (shared.quit)
            break;
        LightLock_Lock(&shared.lock);
        int count = shared.count, generation = shared.generation;
        memcpy(local, shared.examples, count * sizeof local[0]);
        LightLock_Unlock(&shared.lock);
        if (!gesture_ready(local, count))
            continue;

        /* A new example stops the round, and the event it signals starts
         * the next one with that example included. */
        float loss = 0.0f;
        for (int step = 1; step <= ROUND_STEPS; step++) {
            if (shared.quit || shared.generation != generation)
                break;
            loss = gesture_train_step(&train, local, count, &rng);
            if (step % 25 == 0)
                publish(step, loss);
        }
    }
}
```

A round is 300 training steps, `ROUND_STEPS`. Every 25 steps, `publish` copies the weights into `infer` under the lock:

```c
static void publish(int step, float loss)
{
    LightLock_Lock(&shared.lock);
    mlp_copy_params(infer.g, train.g);
    shared.trained = 1;
    shared.step = step;
    shared.loss = loss;
    LightLock_Unlock(&shared.lock);
}
```

`shared.trained` tells the main loop that `infer` has trained weights. `shared.step` and `shared.loss` are for the progress the app draws on screen.

## Step 5: Run the network under the same lock

Hold the lock each time the main loop uses `infer`, so a copy never changes the weights in the middle of a run:

```c
LightLock_Lock(&shared.lock);
ui->show = SHOW_LEARNING;
if (shared.trained) {
    ui->gesture = gesture_classify(&infer, rec, &ui->p);
    ui->distance = gesture_distance(shared.examples, shared.count, rec, ui->gesture);
    ui->show = ui->distance > GESTURE_MAX_DISTANCE ? SHOW_UNKNOWN : SHOW_GESTURE;
}
LightLock_Unlock(&shared.lock);
```

Running the network on one sample of this size takes 0.082 ms on an Old 3DS, so the main loop holds the lock for a short time.

## Step 6: Stop the thread at exit

Set `quit`, wake the thread so it sees the flag, and wait for it to end:

```c
if (worker) {
    shared.quit = 1;
    LightEvent_Signal(&shared.wake);
    threadJoin(worker, U64_MAX);
    threadFree(worker);
}
```

Free both graphs with `mlp_free` after the thread has ended.

## Train in the main loop instead

A small network can train in the main loop, with no thread and no lock. [`examples/3ds-paddle`](https://github.com/0xPayne/mlp3ds/tree/main/examples/3ds-paddle) trains a network with 2 inputs, 64 hidden units, and 1 output this way. After each rally it sets `steps_left` to 400, and runs 4 training steps in each frame until they are done:

```c
for (int i = 0; i < STEPS_PER_FRAME && steps_left > 0; i++, steps_left--)
    ui.loss = paddle_train_step(&net);
```

Each step trains on 16 random samples out of the last 128 the app keeps, so a step costs the same however many samples it holds. Both apps draw their slowest frame of the last 60 on the bottom screen. Watch that number on an Old 3DS when you change the steps per frame.

Your game can now train a network between frames and run the trained weights in its main loop.

## Next steps

[Keep what the player taught](/mlp3ds/technical/save-progress/) saves those weights so they are still there the next time the game starts.
