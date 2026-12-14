#ifndef MLP3DS_INTERNAL_H
#define MLP3DS_INTERNAL_H

#include "mlp3ds.h"

typedef enum {
    OP_INPUT,
    OP_PARAM,
    OP_COUNT
} mlp_op;

typedef struct {
    mlp_op op;
    int    a, b;        /* input node ids, -1 when unused */
    int    rows, cap;   /* live rows, allocated rows */
    int    cols;
    float *val;
    float *grad;        /* NULL for inputs */
} mlp_node;

struct mlp_graph {
    mlp_node   *nodes;
    int         n, cap;
    uint32_t    rng;
    const char *err;
};

int  mlp__push(mlp_graph *g, mlp_op op, int a, int b, int rows, int cols);
int  mlp__fail(mlp_graph *g, const char *msg);
int  mlp__valid(const mlp_graph *g, int node);

#endif
