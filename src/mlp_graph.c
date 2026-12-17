#include <stdlib.h>
#include <string.h>

#include "mlp_internal.h"

/* What mlp_new returns when it cannot allocate: a graph that has already
 * failed, so the caller finds out from mlp_error like any other failure. */
static mlp_graph out_of_memory = { .err = "out of memory" };

mlp_graph *mlp_new(uint32_t seed)
{
    mlp_graph *g = calloc(1, sizeof *g);
    if (!g)
        return &out_of_memory;
    g->rng = seed ? seed : 1;
    return g;
}

void mlp_free(mlp_graph *g)
{
    if (!g || g == &out_of_memory)
        return;
    for (int i = 0; i < g->n; i++) {
        mlp_node *n = &g->nodes[i];
        free(n->val);
        free(n->grad);
        free(n->m);
        free(n->v);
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

/* xorshift32, so every platform draws the same weights from the same seed */
float mlp__uniform(mlp_graph *g)
{
    uint32_t x = g->rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g->rng = x;
    return (x >> 8) * (1.0f / 16777216.0f);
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

    mlp_node n = { op, a, b, rows, rows, cols, NULL, NULL, NULL, NULL };
    if (mlp__ops[op].rowwise)
        n.rows = g->nodes[a].rows;

    size_t size = (size_t)rows * cols;
    int ok = (n.val = calloc(size, sizeof(float))) != NULL;
    if (MLP_TRAINING && op != OP_INPUT)
        ok = ok && (n.grad = calloc(size, sizeof(float)));
    if (MLP_TRAINING && op == OP_PARAM)
        ok = ok && (n.m = calloc(size, sizeof(float)))
                && (n.v = calloc(size, sizeof(float)));
    if (!ok) {
        free(n.val);
        free(n.grad);
        free(n.m);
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

void mlp_set_batch(mlp_graph *g, int rows)
{
    if (g->err)
        return;
    if (rows < 1) {
        mlp__fail(g, "batch needs at least 1 row");
        return;
    }
    for (int i = 0; i < g->n; i++) {
        mlp_node *n = &g->nodes[i];
        if (n->op == OP_INPUT)
            n->rows = rows < n->cap ? rows : n->cap;
        else if (mlp__ops[n->op].rowwise)
            n->rows = g->nodes[n->a].rows;
    }
}

void mlp_forward(mlp_graph *g, int node)
{
    if (g->err || !mlp__valid(g, node))
        return;
    for (int i = 0; i <= node && !g->err; i++) {
        mlp_node *n = &g->nodes[i];
        if (mlp__ops[n->op].forward)
            mlp__ops[n->op].forward(g, n);
    }
}

size_t mlp_bytes(const mlp_graph *g)
{
    if (g == &out_of_memory)
        return 0;
    size_t bytes = sizeof *g + (size_t)g->cap * sizeof *g->nodes;
    for (int i = 0; i < g->n; i++) {
        const mlp_node *n = &g->nodes[i];
        int buffers = 1 + !!n->grad + !!n->m + !!n->v;
        bytes += (size_t)buffers * n->cap * n->cols * sizeof(float);
    }
    return bytes;
}

#ifndef MLP3DS_NO_TRAINING
void mlp_backward(mlp_graph *g, int loss)
{
    if (g->err || !mlp__valid(g, loss))
        return;
    if (g->nodes[loss].cap * g->nodes[loss].cols != 1) {
        mlp__fail(g, "backward needs a 1x1 loss node");
        return;
    }
    if (g->nodes[loss].op == OP_INPUT || g->nodes[loss].op == OP_PARAM) {
        mlp__fail(g, "backward needs a computed loss, not an input or param");
        return;
    }
    for (int i = 0; i <= loss; i++) {
        mlp_node *n = &g->nodes[i];
        if (n->grad)
            memset(n->grad, 0, (size_t)n->cap * n->cols * sizeof(float));
    }
    g->nodes[loss].grad[0] = 1.0f;
    for (int i = loss; i >= 0; i--) {
        mlp_node *n = &g->nodes[i];
        if (mlp__ops[n->op].backward)
            mlp__ops[n->op].backward(g, n);
    }
}

float *mlp_grad(mlp_graph *g, int node)
{
    return mlp__valid(g, node) ? g->nodes[node].grad : NULL;
}
#endif

float *mlp_data(mlp_graph *g, int node)
{
    return mlp__valid(g, node) ? g->nodes[node].val : NULL;
}

int mlp_rows(const mlp_graph *g, int node)
{
    return mlp__valid(g, node) ? g->nodes[node].rows : 0;
}

int mlp_cols(const mlp_graph *g, int node)
{
    return mlp__valid(g, node) ? g->nodes[node].cols : 0;
}

int mlp_argmax(const mlp_graph *g, int node, int row)
{
    if (!mlp__valid(g, node) || row < 0 || row >= g->nodes[node].rows)
        return -1;
    const mlp_node *n = &g->nodes[node];
    const float *v = n->val + (size_t)row * n->cols;
    int best = 0;
    for (int j = 1; j < n->cols; j++)
        if (v[j] > v[best])
            best = j;
    return best;
}
