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
#define HEADER  12  /* magic, version, param count */
#define SHAPE   8   /* rows, cols before each param */

/* memcpy, because embedded data need not be 4-byte aligned */
static void put_u32(unsigned char **p, uint32_t x)
{
    memcpy(*p, &x, sizeof x);
    *p += sizeof x;
}

static uint32_t get_u32(const unsigned char **p)
{
    uint32_t x;
    memcpy(&x, *p, sizeof x);
    *p += sizeof x;
    return x;
}

static uint32_t param_count(const mlp_graph *g)
{
    uint32_t count = 0;
    for (int i = 0; i < g->n; i++)
        count += g->nodes[i].op == OP_PARAM;
    return count;
}

size_t mlp_save_size(const mlp_graph *g)
{
    if (g->err)
        return 0;
    size_t size = HEADER;
    for (int i = 0; i < g->n; i++)
        if (g->nodes[i].op == OP_PARAM)
            size += SHAPE + (size_t)g->nodes[i].rows * g->nodes[i].cols * sizeof(float);
    return size;
}

int mlp_save_mem(const mlp_graph *g, void *buf, size_t size)
{
    size_t need = mlp_save_size(g);
    if (!need || size < need)
        return -1;
    unsigned char *p = buf;
    memcpy(p, "MLP3", 4);
    p += 4;
    put_u32(&p, VERSION);
    put_u32(&p, param_count(g));
    for (int i = 0; i < g->n; i++) {
        const mlp_node *n = &g->nodes[i];
        if (n->op != OP_PARAM)
            continue;
        size_t bytes = (size_t)n->rows * n->cols * sizeof(float);
        put_u32(&p, n->rows);
        put_u32(&p, n->cols);
        memcpy(p, n->val, bytes);
        p += bytes;
    }
    return 0;
}

/* Checks every header and shape before touching the graph, so bad data
 * changes nothing. The size must match exactly, so every read is in bounds. */
int mlp_load_mem(mlp_graph *g, const void *data, size_t size)
{
    size_t need = mlp_save_size(g);
    if (!need || size != need)
        return -1;
    const unsigned char *p = data;
    if (memcmp(p, "MLP3", 4) != 0)
        return -1;
    p += 4;
    if (get_u32(&p) != VERSION || get_u32(&p) != param_count(g))
        return -1;
    for (int i = 0; i < g->n; i++) {
        const mlp_node *n = &g->nodes[i];
        if (n->op != OP_PARAM)
            continue;
        if (get_u32(&p) != (uint32_t)n->rows || get_u32(&p) != (uint32_t)n->cols)
            return -1;
        p += (size_t)n->rows * n->cols * sizeof(float);
    }

    p = (const unsigned char *)data + HEADER;
    for (int i = 0; i < g->n; i++) {
        mlp_node *n = &g->nodes[i];
        if (n->op != OP_PARAM)
            continue;
        size_t bytes = (size_t)n->rows * n->cols * sizeof(float);
        memcpy(n->val, p + SHAPE, bytes);
        p += SHAPE + bytes;
    }
    return 0;
}

static int next_param(const mlp_graph *g, int i)
{
    while (i < g->n && g->nodes[i].op != OP_PARAM)
        i++;
    return i;
}

/* Checks every shape before copying, so a mismatch changes nothing. */
int mlp_copy_params(mlp_graph *dst, const mlp_graph *src)
{
    if (dst->err || src->err)
        return -1;
    if (dst == src)
        return 0;
    int i = next_param(dst, 0), j = next_param(src, 0);
    for (; i < dst->n && j < src->n; i = next_param(dst, i + 1), j = next_param(src, j + 1))
        if (dst->nodes[i].rows != src->nodes[j].rows || dst->nodes[i].cols != src->nodes[j].cols)
            return -1;
    if (i < dst->n || j < src->n)
        return -1;

    for (i = next_param(dst, 0), j = next_param(src, 0); i < dst->n;
         i = next_param(dst, i + 1), j = next_param(src, j + 1))
        memcpy(dst->nodes[i].val, src->nodes[j].val,
               (size_t)src->nodes[j].rows * src->nodes[j].cols * sizeof(float));
    return 0;
}

int mlp_save(const mlp_graph *g, const char *path)
{
    size_t size = mlp_save_size(g);
    unsigned char *buf = size ? malloc(size) : NULL;
    if (!buf)
        return -1;
    mlp_save_mem(g, buf, size);
    FILE *f = fopen(path, "wb");
    int ok = f && fwrite(buf, 1, size, f) == size;
    if (f && fclose(f) != 0)
        ok = 0;
    free(buf);
    return ok ? 0 : -1;
}

/* Reads one byte past the expected size, so a longer file fails too. */
int mlp_load(mlp_graph *g, const char *path)
{
    size_t size = mlp_save_size(g);
    unsigned char *buf = size ? malloc(size + 1) : NULL;
    if (!buf)
        return -1;
    FILE *f = fopen(path, "rb");
    size_t got = f ? fread(buf, 1, size + 1, f) : 0;
    if (f)
        fclose(f);
    int ok = f && mlp_load_mem(g, buf, got) == 0;
    free(buf);
    return ok ? 0 : -1;
}
