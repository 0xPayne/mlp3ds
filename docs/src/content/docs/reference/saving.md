---
title: "Saving and loading"
description: "The functions that save and load weights to files and memory."
---

These functions save a network's weights and load them back, to and from a file or memory. They handle the values of every `mlp_param` node, which includes the `W` and `b` of each `mlp_dense`, in the order you built them. The bytes are described on [Weight file format](/mlp3ds/reference/file-format/).

A weight file holds only weights. It doesn't record the layers, the activations, the batch size, or the optimizer state, so the program that loads it must build the same network. A graph with other activations loads the file without an error and gives different outputs.

## `mlp_save`

Writes every weight in the graph to a file.

```c
int mlp_save(const mlp_graph *g, const char *path);
```

### Parameters

- `path`: The file to write. On a 3DS, a path such as `"sdmc:/3ds/mygame/net.mlp3"` is on the SD card. An existing file is replaced.

### Returns

0 on success. -1 if the save buffer can't be allocated, or if the file can't be opened, written, or closed.

### Caveats

- The folder must exist. `mlp_save` doesn't make folders, so a missing folder returns -1.
- If a write fails partway, an empty or partial file has already replaced the old one. To keep the old file safe, save to a temporary name, then rename it to the real name.
- It allocates `mlp_save_size(g)` bytes for the length of the call. To save without allocating, use `mlp_save_mem` with your own buffer.

### Usage

#### Save to the SD card

Make the folders first. [`examples/3ds-digits/main.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-digits/main.c) saves the player's weights this way.

```c
mkdir("sdmc:/3ds", 0777);
mkdir("sdmc:/3ds/mygame", 0777);
if (mlp_save(g, "sdmc:/3ds/mygame/net.mlp3") != 0)
    printf("could not save the weights\n");
```

## `mlp_load`

Reads every weight in the graph from a file that `mlp_save` or `export_mlp3.py` wrote.

```c
int mlp_load(mlp_graph *g, const char *path);
```

### Parameters

- `path`: The file to read.

### Returns

0 on success. -1 if any of these is true:

- The read buffer can't be allocated.
- The file can't be opened.
- The file's size differs from `mlp_save_size(g)`.
- The file doesn't start with `MLP3` and version 1.
- The file's count of weight matrices, or the rows or columns of any of them, differ from the graph's `mlp_param` nodes.

### Caveats

- Build the graph with the same `mlp_param` nodes as the graph that saved, with the same shapes, in the same order. Each `mlp_dense` counts as two. Otherwise the load returns -1.
- The input's rows can differ, because no weight depends on them. A graph built for one sample loads a file saved by a graph built for 16.
- A failed load changes no weight, so you can try one file, then another.
- It allocates `mlp_save_size(g) + 1` bytes for the length of the call. To load without allocating, use `mlp_load_mem`.

### Usage

#### Load the player's weights, or the shipped ones

Try the SD card first, then the weights in the romfs. The romfs needs `romfsInit()` first. This is the order [`examples/3ds-digits/main.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-digits/main.c) uses.

```c
if (mlp_load(g, "sdmc:/3ds/mygame/net.mlp3") == 0)
    printf("loaded your weights\n");
else if (mlp_load(g, "romfs:/net.mlp3") == 0)
    printf("loaded the shipped weights\n");
else
    printf("no weights found\n");
```

## `mlp_save_size`

Returns the number of bytes a save of the graph takes.

```c
size_t mlp_save_size(const mlp_graph *g);
```

### Returns

The size of the weight file for this graph. [Weight file format](/mlp3ds/reference/file-format/#size) gives the formula.

### Caveats

- The size depends only on the weights. It is the same for any batch size, and the same with or without `MLP3DS_NO_TRAINING`.

### Usage

#### Allocate a buffer for a save

```c
size_t size = mlp_save_size(g);
unsigned char *buf = malloc(size);
if (buf && mlp_save_mem(g, buf, size) == 0)
    store(buf, size);   /* your own code */
free(buf);
```

## `mlp_save_mem`

Writes every weight into a buffer you own, in the weight file format.

```c
int mlp_save_mem(const mlp_graph *g, void *buf, size_t size);
```

### Parameters

- `buf`: The buffer to write to, at any alignment.
- `size`: The bytes `buf` holds.

### Returns

0 on success. -1 if `size` is less than `mlp_save_size(g)`. On -1, `buf` is not touched.

### Caveats

- It writes exactly `mlp_save_size(g)` bytes. The bytes after them are not touched.
- It doesn't allocate or open files, so it works with save data or any buffer you manage.

### Usage

#### Keep trained weights in save data

Write the weights into the buffer your save code stores.

```c
static unsigned char save[4096];
size_t size = mlp_save_size(g);
if (size <= sizeof save && mlp_save_mem(g, save, size) == 0)
    write_save_data(save, size);   /* your own save code */
```

## `mlp_load_mem`

Reads every weight from bytes in memory, in the weight file format.

```c
int mlp_load_mem(mlp_graph *g, const void *data, size_t size);
```

### Parameters

- `data`: The bytes, at any alignment.
- `size`: The number of bytes.

### Returns

0 on success. -1 if any of these is true:

- `size` differs from `mlp_save_size(g)`, by even one byte.
- The bytes don't start with `MLP3` and version 1.
- The count of weight matrices, or the rows or columns of any of them, differ from the graph's `mlp_param` nodes.

### Caveats

- A failed load changes no weight.
- It copies the weights, so you can free or reuse `data` afterward. It doesn't allocate.

### Usage

#### Load weights built into the program

Put the weight file in the template's `data/` folder as `net.bin`. The devkitPro template turns it into `net_bin` and `net_bin_size`. See [`examples/3ds-embedded/main.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-embedded/main.c).

```c
#include "net_bin.h"

if (mlp_load_mem(g, net_bin, net_bin_size) != 0)
    printf("net.bin does not match this network\n");
```

## `mlp_copy_params`

Copies every weight of `src` into `dst`.

```c
int mlp_copy_params(mlp_graph *dst, const mlp_graph *src);
```

### Parameters

- `dst`: The graph to copy into.
- `src`: The graph to copy from.

### Returns

0 on success. -1 if either graph has failed, or if their `mlp_param` nodes differ in count or in any shape. When `dst` and `src` are the same graph, it returns 0 if that graph has not failed.

### Caveats

- Both graphs need the same `mlp_param` nodes, with the same shapes, in the same order. Their batch sizes and other nodes can differ.
- On -1, `dst` is unchanged.
- It takes no lock. See [Threads](/mlp3ds/reference/#threads).

### Usage

#### Copy a training graph into the graph the main loop runs

A training thread trains `train`, built for a batch. The main loop runs `play`, built for one sample. [`examples/3ds-gesture/main.c`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-gesture/main.c) copies every 25 steps, inside a lock.

```c
LightLock_Lock(&lock);
mlp_copy_params(play, train);
LightLock_Unlock(&lock);
```
