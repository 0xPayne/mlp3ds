---
title: "Weight file format"
description: "The byte layout of an mlp3ds weight file."
---

A weight file holds the weights of every `mlp_param` node in a graph, in the order the graph built them. [`mlp_save`](/mlp3ds/reference/saving/#mlp_save) and [`mlp_save_mem`](/mlp3ds/reference/saving/#mlp_save_mem) write it, and [`export_mlp3.py`](/mlp3ds/reference/export-tool/) writes the same bytes from Python. The usual extension is `.mlp3`, or `.bin` for a file the devkitPro template builds into the program.

## Layout

The file is a 12-byte header, then one block for each weight matrix. There is no padding between fields.

| Offset | Size in bytes | Type | Value |
|---|---|---|---|
| 0 | 4 | 4 ASCII characters | `MLP3`, the bytes `4D 4C 50 33` |
| 4 | 4 | `uint32` | The format version, 1 |
| 8 | 4 | `uint32` | The number of weight matrices that follow |
| 12 | | | The first matrix block |

Each matrix block has three fields:

| Offset in the block | Size in bytes | Type | Value |
|---|---|---|---|
| 0 | 4 | `uint32` | Rows |
| 4 | 4 | `uint32` | Columns |
| 8 | `4 * rows * cols` | `float32` | The values, row after row |

The next block starts right after the last value. The file ends after the last block.

## Size

A file is `12` bytes plus `8 + 4 * rows * cols` bytes for each matrix. [`mlp_save_size`](/mlp3ds/reference/saving/#mlp_save_size) returns this number for a graph.

## Byte order

Every number is in the byte order of the machine that wrote it. The 3DS, x86, and arm64 are all little-endian, so a file saved on one loads on the others. `export_mlp3.py` always writes little-endian. The loader doesn't swap bytes.

## Matrix order

The matrices are in the order the graph made its `mlp_param` nodes. Each `mlp_dense` makes two:

1. `W`, with one row for each input number and one column for each unit.
2. `b`, with 1 row and one column for each unit.

A PyTorch `nn.Linear` stores its weight the other way around, units by inputs. `export` transposes it.

## Example

The file [`examples/3ds-embedded/data/xor.bin`](https://github.com/0xPayne/mlp3ds/blob/main/examples/3ds-embedded/data/xor.bin) holds a network with 2 inputs, 8 hidden units, and 2 outputs. Run this command from the repository root to print its first 32 bytes:

```sh
xxd -l 32 examples/3ds-embedded/data/xor.bin
```

It prints the header and the start of the first matrix:

```text
00000000: 4d4c 5033 0100 0000 0400 0000 0200 0000  MLP3............
00000010: 0800 0000 1868 23c0 1588 fe3f 7cd6 0cc0  .....h#....?|...
```

| Bytes | Field | Value |
|---|---|---|
| `4d4c 5033` | Magic | `MLP3` |
| `0100 0000` | Version | 1 |
| `0400 0000` | Matrix count | 4, the `W` and `b` of two dense layers |
| `0200 0000` | Rows of the first `W` | 2 |
| `0800 0000` | Columns of the first `W` | 8 |
| `1868 23c0` | First value of the first `W` | -2.5532284 |

The whole file is 212 bytes: the 12-byte header, 4 shapes of 8 bytes, and 42 floats. The floats fill matrices of 2 by 8, 1 by 8, 8 by 2, and 1 by 2.

## What loading checks

[`mlp_load`](/mlp3ds/reference/saving/#mlp_load) and [`mlp_load_mem`](/mlp3ds/reference/saving/#mlp_load_mem) check all of these before they change any weight:

- The size equals the graph's `mlp_save_size`, to the byte.
- The file starts with `MLP3`.
- The version is 1.
- The matrix count equals the graph's number of `mlp_param` nodes.
- Each matrix's rows and columns equal those of the matching `mlp_param` node.

Loading doesn't check the values. The file has no checksum, no layer types, and no activations.
