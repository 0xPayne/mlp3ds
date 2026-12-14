#include <math.h>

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

void mlp_adam(mlp_graph *g, float lr)
{
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    g->step++;
    float c1 = 1.0f - powf(b1, (float)g->step);
    float c2 = 1.0f - powf(b2, (float)g->step);

    for (int i = 0; i < g->n; i++) {
        mlp_node *n = &g->nodes[i];
        if (n->op != OP_PARAM)
            continue;
        for (int j = 0; j < n->rows * n->cols; j++) {
            float d = n->grad[j];
            n->m[j] = b1 * n->m[j] + (1.0f - b1) * d;
            n->v[j] = b2 * n->v[j] + (1.0f - b2) * d * d;
            n->val[j] -= lr * (n->m[j] / c1) / (sqrtf(n->v[j] / c2) + eps);
        }
    }
}
