---
title: "Keep what the player taught"
description: "How to save a network the player trained and load it the next time the app starts."
---

At the end of this guide, the weights a player trained are still there the next time your game starts. You save them after training, and load them right after you build the network.

## Step 1: Choose where the weights go

- **A file on the SD card.** Write it with `mlp_save`. The digit app does this. Go to step 2.
- **Your game's save data.** Write the weights to a buffer with `mlp_save_mem`, and store the buffer with the rest of your save. Go to step 3.

If a training thread owns the training graph, save the main loop's graph, and hold the lock while you save. [Train while your game runs](/mlp3ds/technical/train-while-running/) sets up that lock.

## Step 2: Save to the SD card

`mlp_save` does not create folders, so create each one first. The digit app saves to `sdmc:/3ds/mlp3ds/digits.mlp3`:

```c
static void save_weights(void)
{
    mkdir("sdmc:/3ds", 0777);
    mkdir(SAVE_DIR, 0777);
    if (mlp_save(a.g, SAVE_PATH))
        say("Could not save to " SAVE_PATH);
}
```

`mkdir` comes from `<sys/stat.h>`. `mlp_save` returns 0 on success and -1 on failure. The digit app calls `save_weights` after each correction the player teaches it, and when training stops. Go to step 4.

## Step 3: Save to your save data

Ask `mlp_save_size` for the number of bytes, then write the weights into a buffer of that size:

```c
size_t size = mlp_save_size(g);
void *buf = malloc(size);
if (buf && mlp_save_mem(g, buf, size) == 0) {
    /* store the size bytes at buf in your save data */
}
free(buf);
```

The size depends only on the network's layers, so a save slot can reserve the same room every time. `mlp_save_size` returns 0 for a graph that failed to build.

## Step 4: Load the weights at startup

Build the network, then load the player's weights. A failed load returns -1 and leaves the graph unchanged, so you can try one source after another. The digit app tries the player's file, then the weights it shipped with:

```c
if (new_network(1))
    say("Out of memory for the network.");
else if (mlp_load(a.g, SAVE_PATH) == 0)
    say("Loaded your weights from the SD card.");
else if (mlp_load(a.g, SHIPPED) == 0)
    say("Loaded the MNIST-trained weights.");
else
    say("No weights found. Press X to train.");
```

If both loads fail, the graph keeps the starting weights it was built with. For save data, call `mlp_load_mem(g, data, size)`. It needs exactly the number of bytes that `mlp_save_size` gave.

**A load fails if the network's layers changed since the save.** The load checks every shape before it changes a weight. If an update to your game changes the network, the old save stops loading, and the next source in the chain loads instead.

## Step 5: Let the player start over

To undo what the player taught, load the original weights and delete the save. The digit app does both when the player presses Y:

```c
if (a.mode == MODE_DRAW && (down & KEY_Y) && mlp_load(a.g, SHIPPED) == 0) {
    remove(SAVE_PATH);
    a.taught = 0;
    a.lessons.count = a.lessons.count ? REPLAY : 0;
    classify();
    say("Back to the MNIST-trained weights.");
}
```

The lines after `remove` forget the drawings the player taught and run the network on the current drawing again.

Your game now keeps the network a player trained from one session to the next.

## Next steps

[The digit app](/mlp3ds/technical/examples/digits/) shows saving and loading inside a full program that trains on the console.
