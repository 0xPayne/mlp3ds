/*
 * mlp3ds: a small neural network library in C99 with reverse-mode autodiff.
 *
 * Build a graph once. Every builder returns a node id, and node ids are
 * created in evaluation order. Nothing allocates after the graph is built.
 *
 * Builders return -1 once the graph has failed, and later builders, forward,
 * backward and optimizer steps do nothing. Check mlp_error() after building
 * instead of checking every call.
 * mlp_new never returns NULL: if it cannot allocate, mlp_error() says so.
 */
#ifndef MLP3DS_H
#define MLP3DS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MLP3DS_VERSION_MAJOR 0
#define MLP3DS_VERSION_MINOR 5
#define MLP3DS_VERSION_PATCH 0
#define MLP3DS_VERSION       "0.5.0"

typedef struct mlp_graph mlp_graph;

/* Making and freeing a graph */
mlp_graph  *mlp_new(uint32_t seed);
void        mlp_free(mlp_graph *g);
const char *mlp_error(const mlp_graph *g);

/* Building. An input holds up to `rows` samples that you write before each
 * forward. Every other builder returns a node whose rows follow the rows of
 * its input. */
int mlp_input(mlp_graph *g, int rows, int cols);
/* x W + b: W initialized He-uniform from the graph's seed, b zero. */
int mlp_dense(mlp_graph *g, int x, int units);
/* Activations, applied to each number: max(x, 0); x, or 0.01x below zero;
 * 1 / (1 + e^-x); tanh(x). */
int mlp_relu(mlp_graph *g, int x);
int mlp_leaky_relu(mlp_graph *g, int x);
int mlp_sigmoid(mlp_graph *g, int x);
int mlp_tanh(mlp_graph *g, int x);
/* Each row turned into probabilities that sum to 1. */
int mlp_softmax(mlp_graph *g, int x);
/* Mean cross-entropy of softmax(logits) against labels, for picking a class.
 * labels has 1 column: each row holds its sample's class, 0 to
 * mlp_cols(logits) - 1. mlp_forward fails the graph on a label that is not
 * a class. A 1x1 node. */
int mlp_softmax_xent(mlp_graph *g, int logits, int labels);
/* Mean squared error of pred against target, for predicting numbers rather
 * than picking a class. Same shape for both. A 1x1 node. */
int mlp_mse(mlp_graph *g, int pred, int target);

/* What mlp_dense is made of. A param is trained, and starts at zero. */
int mlp_param(mlp_graph *g, int rows, int cols);
int mlp_matmul(mlp_graph *g, int a, int b);
int mlp_add_bias(mlp_graph *g, int x, int bias);

/* Running. Use the first `rows` rows of every input, up to the rows it was
 * built with. Fewer than 1 row fails the graph. */
void mlp_set_batch(mlp_graph *g, int rows);
/* Evaluate every node up to and including `node`. */
void mlp_forward(mlp_graph *g, int node);
/* A node's values, row after row, mlp_rows by mlp_cols. Write an input's
 * samples through mlp_data. NULL for a node id that does not exist. */
float *mlp_data(mlp_graph *g, int node);
int    mlp_rows(const mlp_graph *g, int node);
int    mlp_cols(const mlp_graph *g, int node);
/* The column of the largest value in a row of a node: the predicted class
 * when the node is a softmax. -1 for a node or row that does not exist. */
int    mlp_argmax(const mlp_graph *g, int node, int row);

/* Training. Build with -DMLP3DS_NO_TRAINING to leave it out: graphs then
 * keep only their values, about a quarter of the memory for the params. */
#ifndef MLP3DS_NO_TRAINING
/* Fill the grads of every node up to `loss`, which must be a 1x1 node
 * computed by an op, not an input or param. It clears the old grads first,
 * so there is nothing to zero between steps. */
void mlp_backward(mlp_graph *g, int loss);
/* Adam with beta1 0.9, beta2 0.999. 0.001 is a usual rate. */
void mlp_adam(mlp_graph *g, float lr);
/* Move every param against its grad. A momentum of 0 is plain SGD. */
void mlp_sgd(mlp_graph *g, float lr, float momentum);
/* A node's grads, laid out like mlp_data. NULL for inputs. */
float *mlp_grad(mlp_graph *g, int node);
#endif

/* Saving. Save or load every param, in creation order. 0 on success, -1 on
 * failure. Load into a graph built the same way as the one that saved. A
 * failed load leaves the graph unchanged. */
int mlp_save(const mlp_graph *g, const char *path);
int mlp_load(mlp_graph *g, const char *path);

/* The same, to and from memory: weights built into the program, save data,
 * or a copy of another graph's weights. mlp_save_size is the bytes a save
 * takes, 0 for a failed graph. mlp_save_mem needs a buffer at least that big.
 * mlp_load_mem needs exactly that many bytes, at any alignment. */
size_t mlp_save_size(const mlp_graph *g);
int mlp_save_mem(const mlp_graph *g, void *buf, size_t size);
int mlp_load_mem(mlp_graph *g, const void *data, size_t size);

/* Copy every param of src into dst, such as from a graph that trains into
 * one that plays. Both must have the same params in the same order; their
 * batch sizes and other nodes may differ. 0 on success. On -1 dst is
 * unchanged. */
int mlp_copy_params(mlp_graph *dst, const mlp_graph *src);

/* The bytes of memory the graph holds: values, grads, optimizer state and
 * the node table. */
size_t mlp_bytes(const mlp_graph *g);

#ifdef __cplusplus
}
#endif

#endif
