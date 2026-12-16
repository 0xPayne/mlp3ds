#ifndef MLP3DS_MLP_INTERNAL_H
#define MLP3DS_MLP_INTERNAL_H

#include "mlp3ds.h"

/* Built with -DMLP3DS_NO_TRAINING, graphs keep no grads or optimizer state,
 * and the training code is left out. */
#ifdef MLP3DS_NO_TRAINING
#define MLP_TRAINING 0
#else
#define MLP_TRAINING 1
#endif
/* A training-only function in a table, NULL in an inference build so the
 * compiler drops the function. */
#define TRAINING_ONLY(f) (MLP_TRAINING ? (f) : NULL)

typedef enum {
    OP_INPUT,
    OP_PARAM,
    OP_MATMUL,
    OP_ADD_BIAS,
    OP_RELU,
    OP_LEAKY_RELU,
    OP_SIGMOID,
    OP_TANH,
    OP_SOFTMAX,
    OP_SOFTMAX_XENT,
    OP_MSE,
    OP_COUNT
} mlp_op;

typedef struct {
    mlp_op op;
    int    a, b;        /* input node ids, -1 when unused */
    int    rows, cap;   /* live rows, allocated rows */
    int    cols;
    float *val;
    float *grad;        /* NULL for inputs and in an inference build */
    float *m, *v;       /* optimizer state, params only */
} mlp_node;

struct mlp_graph {
    mlp_node   *nodes;
    int         n, cap;
    int         step;   /* Adam steps taken, for its bias correction */
    uint32_t    rng;
    const char *err;
};

typedef struct {
    int  rowwise;   /* output rows follow the rows of input a */
    void (*forward)(mlp_graph *g, mlp_node *n);
    void (*backward)(mlp_graph *g, mlp_node *n);
} mlp_op_def;

extern const mlp_op_def mlp__ops[OP_COUNT];

int   mlp__push(mlp_graph *g, mlp_op op, int a, int b, int rows, int cols);
int   mlp__fail(mlp_graph *g, const char *msg);
int   mlp__valid(const mlp_graph *g, int node);
float mlp__uniform(mlp_graph *g);

#endif
