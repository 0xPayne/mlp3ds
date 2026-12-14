/*
 * mlp3ds: a small neural network library in C99 with reverse-mode autodiff.
 *
 * Build a graph once. Every builder returns a node id, and node ids are
 * created in evaluation order. Nothing allocates after the graph is built.
 *
 * Builders return -1 once the graph has failed. Check mlp_error() after
 * building instead of checking every call.
 */
#ifndef MLP3DS_H
#define MLP3DS_H

#include <stdint.h>

typedef struct mlp_graph mlp_graph;

mlp_graph  *mlp_new(uint32_t seed);
void        mlp_free(mlp_graph *g);
const char *mlp_error(const mlp_graph *g);

/* An input holds up to `rows` samples that you write before each forward. */
int mlp_input(mlp_graph *g, int rows, int cols);
/* A param is trained. It starts at zero. */
int mlp_param(mlp_graph *g, int rows, int cols);

float *mlp_data(mlp_graph *g, int node);
float *mlp_grad(mlp_graph *g, int node);
int    mlp_rows(const mlp_graph *g, int node);
int    mlp_cols(const mlp_graph *g, int node);

#endif
