/*
 * Every op that computes lives here (inputs and params are in mlp_graph.c):
 * its builder checks shapes, its forward fills val, and its backward adds
 * into the grads of its inputs. Backward always adds, because a node may
 * feed more than one consumer.
 *
 * Tensors are row-major, one sample per row.
 */
#include <math.h>
#include <string.h>

#include "mlp_internal.h"

#define NODE(id) (&g->nodes[id])

static int check_inputs(mlp_graph *g, int a, int b)
{
    if (g->err)
        return 0;
    if (!mlp__valid(g, a) || !mlp__valid(g, b)) {
        mlp__fail(g, "invalid node id");
        return 0;
    }
    return 1;
}

static int check_input(mlp_graph *g, int x)
{
    return check_inputs(g, x, x);
}

/*
 * matmul: c = a b
 *
 * Both passes walk the rows of b in the outer loop, so each row of b and of
 * its grad is fetched once per batch, not once per sample. On the Old 3DS,
 * which has no L2 cache, that fetch is the expensive part. Zeros in a are
 * skipped: most pixels of a drawn digit are blank.
 */

/* y += s x, unrolled so four independent multiply-adds are in flight. */
static void axpy(int n, float s, const float *restrict x, float *restrict y)
{
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        float y0 = y[j] + s * x[j], y1 = y[j + 1] + s * x[j + 1];
        float y2 = y[j + 2] + s * x[j + 2], y3 = y[j + 3] + s * x[j + 3];
        y[j] = y0, y[j + 1] = y1, y[j + 2] = y2, y[j + 3] = y3;
    }
    for (; j < n; j++)
        y[j] += s * x[j];
}

static float dot(int n, const float *x, const float *y)
{
    float s0 = 0.0f, s1 = 0.0f;
    int j = 0;
    for (; j + 2 <= n; j += 2) {
        s0 += x[j] * y[j];
        s1 += x[j + 1] * y[j + 1];
    }
    if (j < n)
        s0 += x[j] * y[j];
    return s0 + s1;
}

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
    for (int t = 0; t < k; t++) {
        const float *br = b->val + t * p;
        for (int i = 0; i < c->rows; i++) {
            float s = a->val[i * k + t];
            if (s != 0.0f)
                axpy(p, s, br, c->val + i * p);
        }
    }
}

static void matmul_backward(mlp_graph *g, mlp_node *c)
{
    mlp_node *a = NODE(c->a), *b = NODE(c->b);
    int k = a->cols, p = c->cols;

    for (int t = 0; t < k; t++) {
        const float *br = b->val + t * p;
        float *db = b->grad ? b->grad + t * p : NULL;
        for (int i = 0; i < c->rows; i++) {
            const float *dc = c->grad + i * p;
            float s = a->val[i * k + t];
            if (a->grad)
                a->grad[i * k + t] += dot(p, dc, br);
            if (db && s != 0.0f)
                axpy(p, s, dc, db);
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

/*
 * Activations apply f to each number on its own. Each derivative is written
 * in terms of the output y = f(x), so backward never needs the input.
 */

#define LEAKY_SLOPE 0.01f

static float relu(float x)          { return x > 0.0f ? x : 0.0f; }
static float relu_df(float y)       { return y > 0.0f ? 1.0f : 0.0f; }
static float leaky_relu(float x)    { return x > 0.0f ? x : LEAKY_SLOPE * x; }
static float leaky_relu_df(float y) { return y > 0.0f ? 1.0f : LEAKY_SLOPE; }
static float sigmoid(float x)       { return 1.0f / (1.0f + expf(-x)); }
static float sigmoid_df(float y)    { return y * (1.0f - y); }
static float tanh_df(float y)       { return 1.0f - y * y; }

static const struct {
    float (*f)(float x);
    float (*df)(float y);
} activations[OP_COUNT] = {
    [OP_RELU]       = { relu, TRAINING_ONLY(relu_df) },
    [OP_LEAKY_RELU] = { leaky_relu, TRAINING_ONLY(leaky_relu_df) },
    [OP_SIGMOID]    = { sigmoid, TRAINING_ONLY(sigmoid_df) },
    [OP_TANH]       = { tanhf, TRAINING_ONLY(tanh_df) },
};

/* A node shaped like x, for an op applied to each number or each row */
static int activation(mlp_graph *g, mlp_op op, int x)
{
    if (!check_input(g, x))
        return -1;
    return mlp__push(g, op, x, -1, NODE(x)->cap, NODE(x)->cols);
}

int mlp_relu(mlp_graph *g, int x)       { return activation(g, OP_RELU, x); }
int mlp_leaky_relu(mlp_graph *g, int x) { return activation(g, OP_LEAKY_RELU, x); }
int mlp_sigmoid(mlp_graph *g, int x)    { return activation(g, OP_SIGMOID, x); }
int mlp_tanh(mlp_graph *g, int x)       { return activation(g, OP_TANH, x); }

static void activation_forward(mlp_graph *g, mlp_node *y)
{
    float (*f)(float) = activations[y->op].f;
    const float *x = NODE(y->a)->val;
    for (int i = 0; i < y->rows * y->cols; i++)
        y->val[i] = f(x[i]);
}

static void activation_backward(mlp_graph *g, mlp_node *y)
{
    float (*df)(float) = activations[y->op].df;
    float *dx = NODE(y->a)->grad;
    if (!dx)
        return;
    for (int i = 0; i < y->rows * y->cols; i++)
        dx[i] += y->grad[i] * df(y->val[i]);
}

/* softmax over each row */

static float row_max(const float *x, int n)
{
    float max = x[0];
    for (int j = 1; j < n; j++)
        if (x[j] > max)
            max = x[j];
    return max;
}

/* log(sum(exp(x))), shifted by the max so exp cannot overflow */
static float log_sum_exp(const float *x, int n)
{
    float max = row_max(x, n), sum = 0.0f;
    for (int j = 0; j < n; j++)
        sum += expf(x[j] - max);
    return logf(sum) + max;
}

static void softmax_row(const float *x, float *p, int n)
{
    float max = row_max(x, n), sum = 0.0f;
    for (int j = 0; j < n; j++)
        sum += p[j] = expf(x[j] - max);
    for (int j = 0; j < n; j++)
        p[j] /= sum;
}

int mlp_softmax(mlp_graph *g, int x)
{
    return activation(g, OP_SOFTMAX, x);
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
 * softmax_xent: mean cross-entropy between softmax(logits) and the class in
 * each row of labels. Fusing the two ops makes the gradient p - onehot and
 * avoids log(0).
 */

int mlp_softmax_xent(mlp_graph *g, int logits, int labels)
{
    if (!check_inputs(g, logits, labels))
        return -1;
    if (NODE(logits)->cap != NODE(labels)->cap || NODE(labels)->cols != 1)
        return mlp__fail(g, "softmax_xent: labels need 1 column and the same rows as logits");
    return mlp__push(g, OP_SOFTMAX_XENT, logits, labels, 1, 1);
}

static void softmax_xent_forward(mlp_graph *g, mlp_node *loss)
{
    const mlp_node *x = NODE(loss->a), *y = NODE(loss->b);
    int n = x->cols;
    float total = 0.0f;

    for (int i = 0; i < x->rows; i++) {
        float label = y->val[i];
        if (!(label >= 0 && label < n && label == (int)label)) {   /* NaN fails too */
            mlp__fail(g, "softmax_xent: a label is not a class");
            return;
        }
        const float *xr = x->val + i * n;
        total -= xr[(int)label] - log_sum_exp(xr, n);
    }
    loss->val[0] = total / x->rows;
}

static void softmax_xent_backward(mlp_graph *g, mlp_node *loss)
{
    mlp_node *x = NODE(loss->a);
    const mlp_node *y = NODE(loss->b);
    int n = x->cols;
    float scale = loss->grad[0] / x->rows;

    if (!x->grad)
        return;
    for (int i = 0; i < x->rows; i++) {
        const float *xr = x->val + i * n;
        int label = (int)y->val[i];
        float log_sum = log_sum_exp(xr, n);
        for (int j = 0; j < n; j++)
            x->grad[i * n + j] += scale * (expf(xr[j] - log_sum) - (j == label));
    }
}

/* mse: mean of (pred - target)^2 over every number, like torch.nn.MSELoss. */

int mlp_mse(mlp_graph *g, int pred, int target)
{
    if (!check_inputs(g, pred, target))
        return -1;
    if (NODE(pred)->cap != NODE(target)->cap
            || NODE(pred)->cols != NODE(target)->cols)
        return mlp__fail(g, "mse: pred and target differ in shape");
    return mlp__push(g, OP_MSE, pred, target, 1, 1);
}

static void mse_forward(mlp_graph *g, mlp_node *loss)
{
    const mlp_node *p = NODE(loss->a), *t = NODE(loss->b);
    int n = p->rows * p->cols;
    float total = 0.0f;

    for (int i = 0; i < n; i++) {
        float d = p->val[i] - t->val[i];
        total += d * d;
    }
    loss->val[0] = total / n;
}

static void mse_backward(mlp_graph *g, mlp_node *loss)
{
    mlp_node *p = NODE(loss->a);
    const mlp_node *t = NODE(loss->b);
    int n = p->rows * p->cols;
    float scale = 2.0f * loss->grad[0] / n;

    if (!p->grad)
        return;
    for (int i = 0; i < n; i++)
        p->grad[i] += scale * (p->val[i] - t->val[i]);
}

/* dense: x W + b, with W drawn He-uniform and b zero */

int mlp_dense(mlp_graph *g, int x, int units)
{
    if (!check_input(g, x))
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
    [OP_MATMUL]       = { 1, matmul_forward, TRAINING_ONLY(matmul_backward) },
    [OP_ADD_BIAS]     = { 1, add_bias_forward, TRAINING_ONLY(add_bias_backward) },
    [OP_RELU]         = { 1, activation_forward, TRAINING_ONLY(activation_backward) },
    [OP_LEAKY_RELU]   = { 1, activation_forward, TRAINING_ONLY(activation_backward) },
    [OP_SIGMOID]      = { 1, activation_forward, TRAINING_ONLY(activation_backward) },
    [OP_TANH]         = { 1, activation_forward, TRAINING_ONLY(activation_backward) },
    [OP_SOFTMAX]      = { 1, softmax_forward, TRAINING_ONLY(softmax_backward) },
    [OP_SOFTMAX_XENT] = { 0, softmax_xent_forward, TRAINING_ONLY(softmax_xent_backward) },
    [OP_MSE]          = { 0, mse_forward, TRAINING_ONLY(mse_backward) },
};
