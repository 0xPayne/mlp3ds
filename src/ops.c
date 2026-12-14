/*
 * Every op lives here: its builder checks shapes, its forward fills val,
 * and its backward adds into the grads of its inputs. Backward always adds,
 * because a node may feed more than one consumer.
 *
 * Tensors are row-major, one sample per row.
 */
#include <math.h>
#include <string.h>

#include "internal.h"

#define NODE(id) (&g->nodes[id])

static int check_inputs(mlp_graph *g, int a, int b)
{
    if (g->err)
        return 0;
    if (!mlp__valid(g, a) || (b != -1 && !mlp__valid(g, b))) {
        mlp__fail(g, "invalid node id");
        return 0;
    }
    return 1;
}

/* matmul: c = a b */

int mlp_matmul(mlp_graph *g, int a, int b)
{
    if (!check_inputs(g, a, b))
        return -1;
    if (NODE(a)->cols != NODE(b)->cap)
        return mlp__fail(g, "matmul: inner dimensions differ");
    return mlp__push(g, OP_MATMUL, a, b, NODE(a)->cap, NODE(b)->cols);
}

static void matmul_forward(mlp_graph *g, mlp_node *c)
{
    const mlp_node *a = NODE(c->a), *b = NODE(c->b);
    int k = a->cols, p = c->cols;

    memset(c->val, 0, (size_t)c->rows * p * sizeof(float));
    for (int i = 0; i < c->rows; i++) {
        const float *ar = a->val + i * k;
        float *cr = c->val + i * p;
        for (int t = 0; t < k; t++) {
            float s = ar[t];
            if (s == 0.0f)
                continue;
            const float *br = b->val + t * p;
            for (int j = 0; j < p; j++)
                cr[j] += s * br[j];
        }
    }
}

static void matmul_backward(mlp_graph *g, mlp_node *c)
{
    mlp_node *a = NODE(c->a), *b = NODE(c->b);
    int k = a->cols, p = c->cols;

    for (int i = 0; i < c->rows; i++) {
        const float *ar = a->val + i * k;
        const float *dc = c->grad + i * p;
        for (int t = 0; t < k; t++) {
            const float *br = b->val + t * p;
            if (a->grad) {
                float s = 0.0f;
                for (int j = 0; j < p; j++)
                    s += dc[j] * br[j];
                a->grad[i * k + t] += s;
            }
            if (b->grad && ar[t] != 0.0f) {
                float *db = b->grad + t * p;
                for (int j = 0; j < p; j++)
                    db[j] += ar[t] * dc[j];
            }
        }
    }
}

/* add_bias: y = x + b, with b a single row added to every row of x */

int mlp_add_bias(mlp_graph *g, int x, int bias)
{
    if (!check_inputs(g, x, bias))
        return -1;
    if (NODE(bias)->cap != 1 || NODE(bias)->cols != NODE(x)->cols)
        return mlp__fail(g, "add_bias: bias must be 1 x cols(x)");
    return mlp__push(g, OP_ADD_BIAS, x, bias, NODE(x)->cap, NODE(x)->cols);
}

static void add_bias_forward(mlp_graph *g, mlp_node *y)
{
    const mlp_node *x = NODE(y->a), *b = NODE(y->b);
    for (int i = 0; i < y->rows; i++)
        for (int j = 0; j < y->cols; j++)
            y->val[i * y->cols + j] = x->val[i * y->cols + j] + b->val[j];
}

static void add_bias_backward(mlp_graph *g, mlp_node *y)
{
    mlp_node *x = NODE(y->a), *b = NODE(y->b);
    for (int i = 0; i < y->rows; i++) {
        const float *dy = y->grad + i * y->cols;
        for (int j = 0; j < y->cols; j++) {
            if (x->grad)
                x->grad[i * y->cols + j] += dy[j];
            if (b->grad)
                b->grad[j] += dy[j];
        }
    }
}

/* relu: y = max(x, 0) */

int mlp_relu(mlp_graph *g, int x)
{
    if (!check_inputs(g, x, -1))
        return -1;
    return mlp__push(g, OP_RELU, x, -1, NODE(x)->cap, NODE(x)->cols);
}

static void relu_forward(mlp_graph *g, mlp_node *y)
{
    const float *x = NODE(y->a)->val;
    for (int i = 0; i < y->rows * y->cols; i++)
        y->val[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

static void relu_backward(mlp_graph *g, mlp_node *y)
{
    float *dx = NODE(y->a)->grad;
    if (!dx)
        return;
    for (int i = 0; i < y->rows * y->cols; i++)
        if (y->val[i] > 0.0f)
            dx[i] += y->grad[i];
}

/* softmax over each row */

static void softmax_row(const float *x, float *p, int n)
{
    float max = x[0], sum = 0.0f;
    for (int j = 1; j < n; j++)
        if (x[j] > max)
            max = x[j];
    for (int j = 0; j < n; j++)
        sum += p[j] = expf(x[j] - max);
    for (int j = 0; j < n; j++)
        p[j] /= sum;
}

int mlp_softmax(mlp_graph *g, int x)
{
    if (!check_inputs(g, x, -1))
        return -1;
    return mlp__push(g, OP_SOFTMAX, x, -1, NODE(x)->cap, NODE(x)->cols);
}

static void softmax_forward(mlp_graph *g, mlp_node *y)
{
    const float *x = NODE(y->a)->val;
    for (int i = 0; i < y->rows; i++)
        softmax_row(x + i * y->cols, y->val + i * y->cols, y->cols);
}

static void softmax_backward(mlp_graph *g, mlp_node *y)
{
    float *dx = NODE(y->a)->grad;
    if (!dx)
        return;
    for (int i = 0; i < y->rows; i++) {
        const float *p = y->val + i * y->cols;
        const float *dy = y->grad + i * y->cols;
        float dot = 0.0f;
        for (int j = 0; j < y->cols; j++)
            dot += dy[j] * p[j];
        for (int j = 0; j < y->cols; j++)
            dx[i * y->cols + j] += p[j] * (dy[j] - dot);
    }
}

/*
 * softmax_xent: mean cross-entropy between softmax(logits) and labels.
 * Labels are one probability distribution per row, usually one-hot.
 * Fusing the two ops makes the gradient p - y and avoids log(0).
 */

int mlp_softmax_xent(mlp_graph *g, int logits, int labels)
{
    if (!check_inputs(g, logits, labels))
        return -1;
    if (NODE(logits)->cap != NODE(labels)->cap
            || NODE(logits)->cols != NODE(labels)->cols)
        return mlp__fail(g, "softmax_xent: logits and labels differ in shape");
    return mlp__push(g, OP_SOFTMAX_XENT, logits, labels, 1, 1);
}

static void softmax_xent_forward(mlp_graph *g, mlp_node *loss)
{
    const mlp_node *x = NODE(loss->a), *y = NODE(loss->b);
    int n = x->cols;
    float total = 0.0f;

    for (int i = 0; i < x->rows; i++) {
        const float *xr = x->val + i * n, *yr = y->val + i * n;
        float max = xr[0], sum = 0.0f;
        for (int j = 1; j < n; j++)
            if (xr[j] > max)
                max = xr[j];
        for (int j = 0; j < n; j++)
            sum += expf(xr[j] - max);
        float log_sum = logf(sum) + max;
        for (int j = 0; j < n; j++)
            total -= yr[j] * (xr[j] - log_sum);
    }
    loss->val[0] = total / x->rows;
}

static void softmax_xent_backward(mlp_graph *g, mlp_node *loss)
{
    mlp_node *x = NODE(loss->a);
    const mlp_node *y = NODE(loss->b);
    int n = x->cols;
    float scale = loss->grad[0] / x->rows;
    float p[n];

    if (!x->grad)
        return;
    for (int i = 0; i < x->rows; i++) {
        softmax_row(x->val + i * n, p, n);
        for (int j = 0; j < n; j++)
            x->grad[i * n + j] += scale * (p[j] - y->val[i * n + j]);
    }
}

/* dense: x W + b, with W drawn He-uniform and b zero */

int mlp_dense(mlp_graph *g, int x, int units)
{
    if (!check_inputs(g, x, -1))
        return -1;
    int fan_in = NODE(x)->cols;
    int w = mlp_param(g, fan_in, units);
    int b = mlp_param(g, 1, units);
    if (w < 0 || b < 0)
        return -1;

    float limit = sqrtf(6.0f / fan_in);
    float *wv = NODE(w)->val;
    for (int i = 0; i < fan_in * units; i++)
        wv[i] = (2.0f * mlp__uniform(g) - 1.0f) * limit;

    return mlp_add_bias(g, mlp_matmul(g, x, w), b);
}

const mlp_op_def mlp__ops[OP_COUNT] = {
    [OP_INPUT]        = { 0, NULL, NULL },
    [OP_PARAM]        = { 0, NULL, NULL },
    [OP_MATMUL]       = { 1, matmul_forward, matmul_backward },
    [OP_ADD_BIAS]     = { 1, add_bias_forward, add_bias_backward },
    [OP_RELU]         = { 1, relu_forward, relu_backward },
    [OP_SOFTMAX]      = { 1, softmax_forward, softmax_backward },
    [OP_SOFTMAX_XENT] = { 0, softmax_xent_forward, softmax_xent_backward },
};
