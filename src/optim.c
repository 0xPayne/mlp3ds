#include "internal.h"

void mlp_sgd(mlp_graph *g, float lr, float momentum)
{
    for (int i = 0; i < g->n; i++) {
        mlp_node *n = &g->nodes[i];
        if (n->op != OP_PARAM)
            continue;
        for (int j = 0; j < n->rows * n->cols; j++) {
            n->m[j] = momentum * n->m[j] - lr * n->grad[j];
            n->val[j] += n->m[j];
        }
    }
}
