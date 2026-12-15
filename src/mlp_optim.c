#include <math.h>

#include "mlp_internal.h"

#ifndef MLP3DS_NO_TRAINING

void mlp_sgd(mlp_graph *g, float lr, float momentum)
{
    if (g->err)
        return;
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

/*
 * Adam's bias corrections are folded into the rate and epsilon:
 * lr (m / c1) / (sqrt(v / c2) + eps) = (lr sqrt(c2) / c1) m / (sqrt(v) + eps sqrt(c2)).
 * Each weight then costs one sqrt and one divide.
 */
void mlp_adam(mlp_graph *g, float lr)
{
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    if (g->err)
        return;
    g->step++;
    float c1 = 1.0f - powf(b1, (float)g->step);
    float c2 = sqrtf(1.0f - powf(b2, (float)g->step));
    float rate = lr * c2 / c1, eps_hat = eps * c2;

    for (int i = 0; i < g->n; i++) {
        mlp_node *n = &g->nodes[i];
        if (n->op != OP_PARAM)
            continue;
        float *w = n->val, *m = n->m, *v = n->v;
        const float *grad = n->grad;
        for (int j = 0; j < n->rows * n->cols; j++) {
            float d = grad[j];
            m[j] = b1 * m[j] + (1.0f - b1) * d;
            v[j] = b2 * v[j] + (1.0f - b2) * d * d;
            w[j] -= rate * m[j] / (sqrtf(v[j]) + eps_hat);
        }
    }
}
#endif
