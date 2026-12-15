/*
 * Weight file: "MLP3", u32 version, u32 param count, then for each param
 * u32 rows, u32 cols and rows * cols float32, in the machine's byte order:
 * little-endian on the 3DS, x86 and arm64.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mlp_internal.h"

#define VERSION 1u

static int write_u32(FILE *f, uint32_t x)
{
    return fwrite(&x, sizeof x, 1, f) == 1;
}

static int read_u32(FILE *f, uint32_t want)
{
    uint32_t x;
    return fread(&x, sizeof x, 1, f) == 1 && x == want;
}

static uint32_t param_count(const mlp_graph *g)
{
    uint32_t count = 0;
    for (int i = 0; i < g->n; i++)
        count += g->nodes[i].op == OP_PARAM;
    return count;
}

int mlp_save(const mlp_graph *g, const char *path)
{
    if (g->err)
        return -1;
    FILE *f = fopen(path, "wb");
    if (!f)
        return -1;

    int ok = fwrite("MLP3", 4, 1, f) == 1
          && write_u32(f, VERSION)
          && write_u32(f, param_count(g));
    for (int i = 0; ok && i < g->n; i++) {
        const mlp_node *n = &g->nodes[i];
        if (n->op != OP_PARAM)
            continue;
        size_t size = (size_t)n->rows * n->cols;
        ok = write_u32(f, n->rows) && write_u32(f, n->cols)
          && fwrite(n->val, sizeof(float), size, f) == size;
    }
    return fclose(f) == 0 && ok ? 0 : -1;
}

/* Reads the whole file before touching the graph, so a bad file changes nothing. */
int mlp_load(mlp_graph *g, const char *path)
{
    if (g->err)
        return -1;
    size_t total = 0;
    for (int i = 0; i < g->n; i++)
        if (g->nodes[i].op == OP_PARAM)
            total += (size_t)g->nodes[i].rows * g->nodes[i].cols;

    FILE *f = fopen(path, "rb");
    float *buf = malloc(total * sizeof(float));
    char magic[4];
    int ok = f && buf
          && fread(magic, 4, 1, f) == 1 && memcmp(magic, "MLP3", 4) == 0
          && read_u32(f, VERSION)
          && read_u32(f, param_count(g));

    float *dst = buf;
    for (int i = 0; ok && i < g->n; i++) {
        const mlp_node *n = &g->nodes[i];
        if (n->op != OP_PARAM)
            continue;
        size_t size = (size_t)n->rows * n->cols;
        ok = read_u32(f, n->rows) && read_u32(f, n->cols)
          && fread(dst, sizeof(float), size, f) == size;
        dst += size;
    }

    if (ok) {
        const float *src = buf;
        for (int i = 0; i < g->n; i++) {
            mlp_node *n = &g->nodes[i];
            if (n->op != OP_PARAM)
                continue;
            size_t size = (size_t)n->rows * n->cols;
            memcpy(n->val, src, size * sizeof(float));
            src += size;
        }
    }
    free(buf);
    if (f)
        fclose(f);
    return ok ? 0 : -1;
}
