#include <stdlib.h>
#include <string.h>

#include "internal.h"

mlp_graph *mlp_new(uint32_t seed)
{
    mlp_graph *g = calloc(1, sizeof *g);
    if (g)
        g->rng = seed ? seed : 1;
    return g;
}

void mlp_free(mlp_graph *g)
{
    if (!g)
        return;
    for (int i = 0; i < g->n; i++) {
        free(g->nodes[i].val);
        free(g->nodes[i].grad);
    }
    free(g->nodes);
    free(g);
}

const char *mlp_error(const mlp_graph *g)
{
    return g->err;
}

int mlp__fail(mlp_graph *g, const char *msg)
{
    if (!g->err)
        g->err = msg;
    return -1;
}

int mlp__valid(const mlp_graph *g, int node)
{
    return node >= 0 && node < g->n;
}

int mlp__push(mlp_graph *g, mlp_op op, int a, int b, int rows, int cols)
{
    if (g->err)
        return -1;
    if (rows < 1 || cols < 1)
        return mlp__fail(g, "shape must be at least 1x1");

    if (g->n == g->cap) {
        int cap = g->cap ? g->cap * 2 : 16;
        mlp_node *nodes = realloc(g->nodes, cap * sizeof *nodes);
        if (!nodes)
            return mlp__fail(g, "out of memory");
        g->nodes = nodes;
        g->cap = cap;
    }

    size_t size = (size_t)rows * cols;
    mlp_node n = { op, a, b, rows, rows, cols, NULL, NULL };
    n.val = calloc(size, sizeof(float));
    if (op != OP_INPUT)
        n.grad = calloc(size, sizeof(float));
    if (!n.val || (op != OP_INPUT && !n.grad)) {
        free(n.val);
        free(n.grad);
        return mlp__fail(g, "out of memory");
    }

    g->nodes[g->n] = n;
    return g->n++;
}

int mlp_input(mlp_graph *g, int rows, int cols)
{
    return mlp__push(g, OP_INPUT, -1, -1, rows, cols);
}

int mlp_param(mlp_graph *g, int rows, int cols)
{
    return mlp__push(g, OP_PARAM, -1, -1, rows, cols);
}

float *mlp_data(mlp_graph *g, int node)
{
    return mlp__valid(g, node) ? g->nodes[node].val : NULL;
}

float *mlp_grad(mlp_graph *g, int node)
{
    return mlp__valid(g, node) ? g->nodes[node].grad : NULL;
}

int mlp_rows(const mlp_graph *g, int node)
{
    return mlp__valid(g, node) ? g->nodes[node].rows : 0;
}

int mlp_cols(const mlp_graph *g, int node)
{
    return mlp__valid(g, node) ? g->nodes[node].cols : 0;
}
