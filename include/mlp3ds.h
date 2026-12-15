/*
 * mlp3ds: a small neural network library in C99 with reverse-mode autodiff.
 *
 * Build a graph once. Every builder returns a node id, and node ids are
 * created in evaluation order. Nothing allocates after the graph is built.
 *
 * Builders return -1 once the graph has failed, and every later call does
 * nothing. Check mlp_error() after building instead of checking every call.
 * mlp_new never returns NULL: if it cannot allocate, mlp_error() says so.
 */
#ifndef MLP3DS_H
#define MLP3DS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MLP3DS_VERSION_MAJOR 0
#define MLP3DS_VERSION_MINOR 3
#define MLP3DS_VERSION_PATCH 1
#define MLP3DS_VERSION       "0.3.1"

typedef struct mlp_graph mlp_graph;

mlp_graph  *mlp_new(uint32_t seed);
void        mlp_free(mlp_graph *g);
const char *mlp_error(const mlp_graph *g);

/* An input holds up to `rows` samples that you write before each forward. */
int mlp_input(mlp_graph *g, int rows, int cols);
/* A param is trained. It starts at zero. */
int mlp_param(mlp_graph *g, int rows, int cols);

/* Ops. Each returns a new node whose rows follow the rows of its input. */
int mlp_matmul(mlp_graph *g, int a, int b);
int mlp_add_bias(mlp_graph *g, int x, int bias);
/* Activations, applied to each number: max(x, 0), x or 0.01x, 1 / (1 + e^-x)
 * and tanh(x). */
int mlp_relu(mlp_graph *g, int x);
int mlp_leaky_relu(mlp_graph *g, int x);
int mlp_sigmoid(mlp_graph *g, int x);
int mlp_tanh(mlp_graph *g, int x);
int mlp_softmax(mlp_graph *g, int x);
/* Mean cross-entropy of softmax(logits) against labels. A 1x1 node. */
int mlp_softmax_xent(mlp_graph *g, int logits, int labels);
/* x W + b, with W initialized He-uniform from the graph's seed. */
int mlp_dense(mlp_graph *g, int x, int units);

/* Use the first `rows` rows of every input, up to the rows it was built with. */
void mlp_set_batch(mlp_graph *g, int rows);
/* Evaluate every node up to and including `node`. */
void mlp_forward(mlp_graph *g, int node);
/* Fill the grads of every node up to `loss`, which must be 1x1. */
void mlp_backward(mlp_graph *g, int loss);
void mlp_sgd(mlp_graph *g, float lr, float momentum);
void mlp_adam(mlp_graph *g, float lr);

/* Save or load every param, in creation order. 0 on success, -1 on failure.
 * A failed load leaves the graph unchanged. */
int mlp_save(const mlp_graph *g, const char *path);
int mlp_load(mlp_graph *g, const char *path);

float *mlp_data(mlp_graph *g, int node);
float *mlp_grad(mlp_graph *g, int node);
int    mlp_rows(const mlp_graph *g, int node);
int    mlp_cols(const mlp_graph *g, int node);

#ifdef __cplusplus
}
#endif

#endif
