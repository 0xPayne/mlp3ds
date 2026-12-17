#include <math.h>
#include <stdio.h>
#include <string.h>

#include "mlp3ds.h"

static int failures;

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__,  \
                    #cond);                                            \
            failures++;                                                \
        }                                                              \
    } while (0)

static uint32_t rng = 12345;

static float uniform(float lo, float hi)
{
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return lo + (hi - lo) * (rng >> 8) * (1.0f / 16777216.0f);
}

/* Values in +-[0.1, 1], so no relu input sits near its kink. */
static void randomize(mlp_graph *g, int node)
{
    float *v = mlp_data(g, node);
    for (int i = 0; i < mlp_rows(g, node) * mlp_cols(g, node); i++)
        v[i] = uniform(0.1f, 1.0f) * (uniform(0, 1) < 0.5f ? -1 : 1);
}

/* A labels input of `rows` samples, the class of sample i being i % classes. */
static int labels_for(mlp_graph *g, int rows, int classes)
{
    int y = mlp_input(g, rows, 1);
    float *v = mlp_data(g, y);
    for (int i = 0; v && i < rows; i++)
        v[i] = (float)(i % classes);
    return y;
}

/*
 * Worst relative error between each param's analytic grad and a central
 * difference of the loss. The step is large enough that float rounding in
 * the loss stays small, so inputs to ReLU-like ops must sit further than
 * the step from zero: randomize() keeps them at least 0.1 away.
 */
static float grad_error(mlp_graph *g, int loss, const int *params, int n)
{
    const float eps = 1e-2f;
    float worst = 0.0f;

    mlp_forward(g, loss);
    mlp_backward(g, loss);
    for (int p = 0; p < n; p++) {
        float *v = mlp_data(g, params[p]);
        float *grad = mlp_grad(g, params[p]);
        for (int i = 0; i < mlp_rows(g, params[p]) * mlp_cols(g, params[p]); i++) {
            float saved = v[i];
            v[i] = saved + eps;
            mlp_forward(g, loss);
            float up = mlp_data(g, loss)[0];
            v[i] = saved - eps;
            mlp_forward(g, loss);
            float down = mlp_data(g, loss)[0];
            v[i] = saved;

            float numeric = (up - down) / (2 * eps);
            float err = fabsf(numeric - grad[i])
                      / fmaxf(1e-2f, fabsf(numeric) + fabsf(grad[i]));
            if (err > worst)
                worst = err;
        }
    }
    return worst;
}

static void test_leaves(void)
{
    mlp_graph *g = mlp_new(1);
    int x = mlp_input(g, 4, 3);
    int w = mlp_param(g, 3, 2);

    CHECK(x == 0 && w == 1);
    CHECK(mlp_rows(g, x) == 4 && mlp_cols(g, x) == 3);
    CHECK(mlp_rows(g, w) == 3 && mlp_cols(g, w) == 2);
    CHECK(mlp_grad(g, x) == NULL);
    CHECK(mlp_grad(g, w) != NULL);
    CHECK(mlp_data(g, w)[5] == 0.0f);
    CHECK(mlp_error(g) == NULL);
    mlp_free(g);
}

static void test_errors_stick(void)
{
    mlp_graph *g = mlp_new(1);
    CHECK(mlp_input(g, 0, 3) == -1);
    CHECK(mlp_error(g) != NULL);
    CHECK(mlp_param(g, 2, 2) == -1);
    CHECK(mlp_data(g, 0) == NULL);
    mlp_free(g);

    g = mlp_new(1);
    int a = mlp_param(g, 2, 3);
    int b = mlp_param(g, 2, 3);
    CHECK(mlp_matmul(g, a, b) == -1);
    CHECK(mlp_relu(g, a) == -1);
    CHECK(strstr(mlp_error(g), "matmul") != NULL);

    float before = mlp_data(g, a)[0];
    mlp_grad(g, a)[0] = 1.0f;
    mlp_adam(g, 0.1f);
    mlp_sgd(g, 0.1f, 0.9f);
    CHECK(mlp_data(g, a)[0] == before);
    CHECK(mlp_save(g, "build/failed.mlp3") == -1);
    CHECK(mlp_save_size(g) == 0);
    mlp_free(g);
}

/* -1 is never a valid second input: each two-input builder fails the graph. */
static void test_bad_second_input(void)
{
    int (*builders[])(mlp_graph *, int, int) = {
        mlp_matmul, mlp_add_bias, mlp_softmax_xent, mlp_mse,
    };
    for (size_t i = 0; i < sizeof builders / sizeof *builders; i++) {
        mlp_graph *g = mlp_new(1);
        int x = mlp_input(g, 1, 1);
        CHECK(builders[i](g, x, -1) == -1);
        CHECK(mlp_error(g) && strstr(mlp_error(g), "invalid node id"));
        mlp_free(g);
    }
}

/* A loss must be computed by an op: an input or a param fails the graph. */
static void test_backward_leaf_loss(void)
{
    mlp_graph *g = mlp_new(1);
    int x = mlp_input(g, 1, 1);
    mlp_backward(g, x);
    CHECK(mlp_error(g) && strstr(mlp_error(g), "backward"));
    mlp_free(g);

    g = mlp_new(1);
    int w = mlp_param(g, 1, 1);
    mlp_backward(g, w);
    CHECK(mlp_error(g) && strstr(mlp_error(g), "backward"));
    CHECK(mlp_grad(g, w)[0] == 0.0f);
    mlp_free(g);
}

static void test_grad_matmul(void)
{
    mlp_graph *g = mlp_new(1);
    int a = mlp_param(g, 3, 4), b = mlp_param(g, 4, 5);
    int loss = mlp_softmax_xent(g, mlp_matmul(g, a, b), labels_for(g, 3, 5));
    int params[] = { a, b };
    randomize(g, a);
    randomize(g, b);
    CHECK(grad_error(g, loss, params, 2) < 1e-2f);
    mlp_free(g);
}

static void test_grad_add_bias(void)
{
    mlp_graph *g = mlp_new(1);
    int x = mlp_param(g, 3, 4), b = mlp_param(g, 1, 4);
    int loss = mlp_softmax_xent(g, mlp_add_bias(g, x, b), labels_for(g, 3, 4));
    int params[] = { x, b };
    randomize(g, x);
    randomize(g, b);
    CHECK(grad_error(g, loss, params, 2) < 1e-2f);
    mlp_free(g);
}

typedef int (*activation_fn)(mlp_graph *g, int x);

static const activation_fn activations[] = {
    mlp_relu, mlp_leaky_relu, mlp_sigmoid, mlp_tanh,
};
#define ACTIVATIONS (int)(sizeof activations / sizeof *activations)

static void test_activation_values(void)
{
    const float in[] = { -2.0f, 0.0f, 0.5f };
    const float want[ACTIVATIONS][3] = {
        { 0.0f, 0.0f, 0.5f },
        { -0.02f, 0.0f, 0.5f },
        { 0.1192029f, 0.5f, 0.6224593f },
        { -0.9640276f, 0.0f, 0.4621172f },
    };
    for (int a = 0; a < ACTIVATIONS; a++) {
        mlp_graph *g = mlp_new(1);
        int x = mlp_input(g, 1, 3);
        int y = activations[a](g, x);
        memcpy(mlp_data(g, x), in, sizeof in);
        mlp_forward(g, y);
        for (int i = 0; i < 3; i++)
            CHECK(fabsf(mlp_data(g, y)[i] - want[a][i]) < 1e-5f);
        mlp_free(g);
    }
}

static void test_grad_activations(void)
{
    for (int a = 0; a < ACTIVATIONS; a++) {
        mlp_graph *g = mlp_new(1);
        int x = mlp_param(g, 3, 4);
        int loss = mlp_softmax_xent(g, activations[a](g, x), labels_for(g, 3, 4));
        randomize(g, x);
        CHECK(grad_error(g, loss, &x, 1) < 1e-2f);
        mlp_free(g);
    }
}

static void test_grad_softmax(void)
{
    mlp_graph *g = mlp_new(1);
    int x = mlp_param(g, 3, 4);
    int loss = mlp_softmax_xent(g, mlp_softmax(g, x), labels_for(g, 3, 4));
    randomize(g, x);
    CHECK(grad_error(g, loss, &x, 1) < 1e-2f);
    mlp_free(g);
}

static void test_grad_mlp(void)
{
    mlp_graph *g = mlp_new(1);
    int x = mlp_input(g, 5, 6);
    int w1 = mlp_param(g, 6, 8), b1 = mlp_param(g, 1, 8);
    int w2 = mlp_param(g, 8, 3), b2 = mlp_param(g, 1, 3);
    int h = mlp_tanh(g, mlp_add_bias(g, mlp_matmul(g, x, w1), b1));
    int logits = mlp_add_bias(g, mlp_matmul(g, h, w2), b2);
    int loss = mlp_softmax_xent(g, logits, labels_for(g, 5, 3));
    int params[] = { w1, b1, w2, b2 };
    for (int i = 0; i < 4; i++)
        randomize(g, params[i]);
    randomize(g, x);
    CHECK(mlp_error(g) == NULL);
    CHECK(grad_error(g, loss, params, 4) < 1e-2f);
    mlp_free(g);
}

/* Labels are one class per row. Anything else fails the graph. */
static void test_softmax_xent_labels(void)
{
    mlp_graph *g = mlp_new(1);
    int logits = mlp_input(g, 2, 4), y = mlp_input(g, 2, 1);
    int loss = mlp_softmax_xent(g, logits, y);
    mlp_forward(g, loss);
    CHECK(fabsf(mlp_data(g, loss)[0] - logf(4)) < 1e-6f);
    mlp_free(g);

    g = mlp_new(1);
    CHECK(mlp_softmax_xent(g, mlp_input(g, 2, 4), mlp_input(g, 2, 4)) == -1);
    CHECK(mlp_error(g) && strstr(mlp_error(g), "labels need 1 column"));
    mlp_free(g);

    const float bad[] = { 4, -1, 1.5f, NAN };
    for (int i = 0; i < 4; i++) {
        g = mlp_new(1);
        logits = mlp_input(g, 1, 4);
        y = mlp_input(g, 1, 1);
        loss = mlp_softmax_xent(g, logits, y);
        mlp_data(g, y)[0] = bad[i];
        mlp_forward(g, loss);
        CHECK(mlp_error(g) && strstr(mlp_error(g), "a label is not a class"));
        mlp_free(g);
    }
}

static void test_mse(void)
{
    mlp_graph *g = mlp_new(1);
    int x = mlp_input(g, 2, 2), b = mlp_param(g, 1, 2), target = mlp_input(g, 2, 2);
    int pred = mlp_add_bias(g, x, b);
    int loss = mlp_mse(g, pred, target);
    const float p[] = { 1, 2, 3, 4 }, t[] = { 1, 0, 4, 1 };
    memcpy(mlp_data(g, x), p, sizeof p);
    memcpy(mlp_data(g, target), t, sizeof t);
    mlp_forward(g, loss);
    CHECK(fabsf(mlp_data(g, loss)[0] - 3.5f) < 1e-6f);   /* (0+4+1+9)/4 */
    mlp_set_batch(g, 1);
    mlp_forward(g, loss);
    CHECK(fabsf(mlp_data(g, loss)[0] - 2.0f) < 1e-6f);   /* first row: (0+4)/2 */
    mlp_set_batch(g, 2);
    randomize(g, b);
    randomize(g, target);
    CHECK(grad_error(g, loss, &b, 1) < 1e-2f);
    CHECK(mlp_mse(g, pred, mlp_input(g, 2, 3)) == -1);
    mlp_free(g);
}

/* A network with no output activation learns y = 2x + 1 with mse. */
static void test_mse_learns_line(void)
{
    mlp_graph *g = mlp_new(3);
    int x = mlp_input(g, 8, 1), y = mlp_input(g, 8, 1);
    int pred = mlp_dense(g, x, 1);
    int loss = mlp_mse(g, pred, y);
    for (int i = 0; i < 8; i++) {
        mlp_data(g, x)[i] = i / 4.0f - 1.0f;
        mlp_data(g, y)[i] = 2.0f * mlp_data(g, x)[i] + 1.0f;
    }
    for (int step = 0; step < 500; step++) {
        mlp_forward(g, loss);
        mlp_backward(g, loss);
        mlp_adam(g, 0.05f);
    }
    mlp_forward(g, loss);
    CHECK(mlp_data(g, loss)[0] < 1e-4f);
    mlp_free(g);
}

static void test_set_batch(void)
{
    mlp_graph *big = mlp_new(7), *small = mlp_new(7);
    int xb = mlp_input(big, 4, 3), xs = mlp_input(small, 2, 3);
    int db = mlp_dense(big, xb, 2);
    int lb = mlp_softmax_xent(big, db, labels_for(big, 4, 2));
    int ls = mlp_softmax_xent(small, mlp_dense(small, xs, 2), labels_for(small, 2, 2));
    randomize(big, xb);
    memcpy(mlp_data(small, xs), mlp_data(big, xb), 2 * 3 * sizeof(float));

    mlp_set_batch(big, 2);
    mlp_forward(big, lb);
    mlp_forward(small, ls);
    CHECK(mlp_rows(big, db) == 2);
    CHECK(fabsf(mlp_data(big, lb)[0] - mlp_data(small, ls)[0]) < 1e-6f);

    mlp_set_batch(big, 99);
    CHECK(mlp_rows(big, xb) == 4);

    /* Fewer than 1 row fails the graph instead of running a broken batch */
    mlp_set_batch(small, 0);
    CHECK(mlp_error(small) && strstr(mlp_error(small), "batch"));
    CHECK(mlp_rows(small, xs) == 2);
    mlp_graph *neg = mlp_new(7);
    int xn = mlp_input(neg, 2, 3);
    int ln = mlp_dense(neg, xn, 2);
    mlp_set_batch(neg, -2);
    mlp_forward(neg, ln);
    CHECK(mlp_error(neg) && mlp_rows(neg, xn) == 2);
    mlp_free(neg);
    mlp_free(big);
    mlp_free(small);
}

static void test_learns_xor(void)
{
    mlp_graph *g = mlp_new(3);
    int x = mlp_input(g, 4, 2);
    int y = mlp_input(g, 4, 1);
    int logits = mlp_dense(g, mlp_relu(g, mlp_dense(g, x, 8)), 2);
    int probs = mlp_softmax(g, logits);
    int loss = mlp_softmax_xent(g, logits, y);
    const float in[] = { 0, 0, 0, 1, 1, 0, 1, 1 };
    const float out[] = { 0, 1, 1, 0 };
    memcpy(mlp_data(g, x), in, sizeof in);
    memcpy(mlp_data(g, y), out, sizeof out);

    for (int step = 0; step < 2000; step++) {
        mlp_forward(g, loss);
        mlp_backward(g, loss);
        mlp_sgd(g, 0.1f, 0.9f);
    }
    mlp_forward(g, loss);
    CHECK(mlp_data(g, loss)[0] < 0.01f);
    for (int i = 0; i < 4; i++)
        CHECK(mlp_argmax(g, probs, i) == (int)out[i]);
    mlp_free(g);
}

static void test_save_load(void)
{
    const char *path = "build/test.mlp3";
    mlp_graph *a = mlp_new(5), *b = mlp_new(6), *other = mlp_new(5);
    int xa = mlp_input(a, 2, 3), xb = mlp_input(b, 2, 3);
    int pa = mlp_softmax(a, mlp_dense(a, mlp_relu(a, mlp_dense(a, xa, 4)), 2));
    int pb = mlp_softmax(b, mlp_dense(b, mlp_relu(b, mlp_dense(b, xb, 4)), 2));
    mlp_dense(other, mlp_input(other, 2, 3), 5);
    randomize(a, xa);
    memcpy(mlp_data(b, xb), mlp_data(a, xa), 6 * sizeof(float));

    CHECK(mlp_save(a, path) == 0);
    CHECK(mlp_load(b, path) == 0);
    mlp_forward(a, pa);
    mlp_forward(b, pb);
    CHECK(memcmp(mlp_data(a, pa), mlp_data(b, pb), 4 * sizeof(float)) == 0);

    float before = mlp_data(other, 1)[0];
    CHECK(mlp_load(other, path) == -1);
    CHECK(mlp_data(other, 1)[0] == before);
    CHECK(mlp_load(b, "build/missing.mlp3") == -1);

    FILE *f = fopen(path, "ab");
    fputc(0, f);
    fclose(f);
    CHECK(mlp_load(b, path) == -1);   /* one byte too long */

    f = fopen(path, "r+b");
    fputc('X', f);
    fclose(f);
    CHECK(mlp_load(b, path) == -1);
    remove(path);
    mlp_free(a);
    mlp_free(b);
    mlp_free(other);
}

static void test_save_load_mem(void)
{
    const char *path = "build/test_mem.mlp3";
    mlp_graph *a = mlp_new(5), *b = mlp_new(6), *other = mlp_new(5);
    mlp_dense(a, mlp_dense(a, mlp_input(a, 1, 3), 4), 2);
    mlp_dense(b, mlp_dense(b, mlp_input(b, 1, 3), 4), 2);
    mlp_dense(other, mlp_input(other, 1, 3), 5);

    /* header, then rows, cols and floats for 3x4, 1x4, 4x2 and 1x2 */
    size_t size = mlp_save_size(a);
    CHECK(size == 12 + 4 * 8 + (12 + 4 + 8 + 2) * sizeof(float));
    unsigned char buf[256], file[256];
    CHECK(size <= sizeof buf - 1);
    CHECK(mlp_save_mem(a, buf, size - 1) == -1);
    CHECK(mlp_save_mem(a, buf, size) == 0);

    /* The file holds the same bytes. */
    CHECK(mlp_save(a, path) == 0);
    FILE *f = fopen(path, "rb");
    CHECK(f && fread(file, 1, sizeof file, f) == size);
    if (f)
        fclose(f);
    CHECK(memcmp(buf, file, size) == 0);
    remove(path);

    /* Loads at any alignment, and only with the exact size. */
    memmove(buf + 1, buf, size);
    CHECK(mlp_load_mem(b, buf + 1, size - 1) == -1);
    CHECK(mlp_load_mem(b, buf + 1, size + 1) == -1);
    CHECK(mlp_load_mem(b, buf + 1, size) == 0);
    CHECK(mlp_save_mem(b, file, size) == 0);
    CHECK(memcmp(file, buf + 1, size) == 0);

    /* A different graph, or a changed shape, leaves the graph unchanged. */
    float before = mlp_data(other, 1)[0];
    CHECK(mlp_load_mem(other, buf + 1, size) == -1);
    CHECK(mlp_load_mem(other, buf + 1, mlp_save_size(other)) == -1);
    CHECK(mlp_data(other, 1)[0] == before);
    buf[1 + 12] = 7;   /* first param's rows */
    before = mlp_data(b, 1)[0];
    mlp_data(b, 1)[0] = before + 1;
    CHECK(mlp_load_mem(b, buf + 1, size) == -1);
    CHECK(mlp_data(b, 1)[0] == before + 1);

    mlp_free(a);
    mlp_free(b);
    mlp_free(other);
}

/* A graph that trains hands its weights to one with another batch size. */
static void test_copy_params(void)
{
    mlp_graph *train = mlp_new(1), *play = mlp_new(2), *other = mlp_new(3);
    int xt = mlp_input(train, 4, 3), xp = mlp_input(play, 1, 3);
    int pt = mlp_softmax(train, mlp_dense(train, mlp_relu(train, mlp_dense(train, xt, 5)), 2));
    int pp = mlp_softmax(play, mlp_dense(play, mlp_relu(play, mlp_dense(play, xp, 5)), 2));
    mlp_dense(other, mlp_dense(other, mlp_input(other, 1, 3), 4), 2);
    randomize(play, xp);

    unsigned char want[512], got[512];
    size_t size = mlp_save_size(train);
    CHECK(size <= sizeof want && size == mlp_save_size(play));
    CHECK(mlp_copy_params(play, train) == 0);
    mlp_save_mem(train, want, sizeof want);
    mlp_save_mem(play, got, sizeof got);
    CHECK(memcmp(want, got, size) == 0);
    CHECK(mlp_copy_params(play, play) == 0);

    /* So play answers a sample exactly as train does. */
    const float sample[] = { 0.5f, -1.0f, 2.0f };
    memcpy(mlp_data(train, xt), sample, sizeof sample);
    memcpy(mlp_data(play, xp), sample, sizeof sample);
    mlp_forward(train, pt);
    mlp_forward(play, pp);
    CHECK(memcmp(mlp_data(train, pt), mlp_data(play, pp), 2 * sizeof(float)) == 0);

    /* Different shapes leave dst unchanged, either way round. */
    mlp_save_mem(other, want, sizeof want);
    CHECK(mlp_copy_params(other, train) == -1);
    CHECK(mlp_copy_params(train, other) == -1);
    mlp_save_mem(other, got, sizeof got);
    CHECK(memcmp(want, got, mlp_save_size(other)) == 0);

    mlp_graph *failed = mlp_new(4);
    mlp_matmul(failed, 5, 5);
    CHECK(mlp_copy_params(play, failed) == -1);
    CHECK(mlp_copy_params(failed, play) == -1);
    mlp_free(failed);
    mlp_free(train);
    mlp_free(play);
    mlp_free(other);
}

static void test_argmax(void)
{
    mlp_graph *g = mlp_new(1);
    int x = mlp_input(g, 2, 3);
    const float v[] = { 0.1f, 0.7f, 0.2f,  -1.0f, -3.0f, -2.0f };
    memcpy(mlp_data(g, x), v, sizeof v);
    CHECK(mlp_argmax(g, x, 0) == 1);
    CHECK(mlp_argmax(g, x, 1) == 0);
    CHECK(mlp_argmax(g, x, 2) == -1);
    CHECK(mlp_argmax(g, x, -1) == -1);
    CHECK(mlp_argmax(g, 7, 0) == -1);
    mlp_set_batch(g, 1);
    CHECK(mlp_argmax(g, x, 1) == -1);
    mlp_free(g);
}

/* A training graph also holds a grad for every node but the input, and
 * Adam's two buffers for every param. */
static void test_bytes(void)
{
    mlp_graph *g = mlp_new(1);
    int probs = mlp_softmax(g, mlp_dense(g, mlp_relu(g, mlp_dense(g, mlp_input(g, 1, 784), 128)), 10));
    /* Node 0 is the input. mlp_dense adds weights, bias, matmul and add, so
     * nodes 1, 2, 6 and 7 are params. */
    size_t expect = 0;
    for (int i = 0; i <= probs; i++) {
        size_t buffers = i == 0 ? 1 : (i == 1 || i == 2 || i == 6 || i == 7) ? 4 : 2;
        expect += buffers * mlp_rows(g, i) * mlp_cols(g, i) * sizeof(float);
    }
    size_t bytes = mlp_bytes(g);
    printf("784-128-10 for one sample, training build: %zu bytes\n", bytes);
    CHECK(bytes >= expect && bytes - expect < 4096);
    mlp_free(g);
}

/* Every activation can carry a hidden layer that learns XOR. */
static void test_adam_learns_xor(void)
{
    for (int a = 0; a < ACTIVATIONS; a++) {
        mlp_graph *g = mlp_new(3);
        int x = mlp_input(g, 4, 2), y = mlp_input(g, 4, 1);
        int hidden = activations[a](g, mlp_dense(g, x, 8));
        int loss = mlp_softmax_xent(g, mlp_dense(g, hidden, 2), y);
        const float in[] = { 0, 0, 0, 1, 1, 0, 1, 1 };
        const float out[] = { 0, 1, 1, 0 };
        memcpy(mlp_data(g, x), in, sizeof in);
        memcpy(mlp_data(g, y), out, sizeof out);
        for (int step = 0; step < 500; step++) {
            mlp_forward(g, loss);
            mlp_backward(g, loss);
            mlp_adam(g, 0.05f);
        }
        mlp_forward(g, loss);
        CHECK(mlp_data(g, loss)[0] < 0.01f);
        mlp_free(g);
    }
}

static void test_version(void)
{
    char v[32];
    snprintf(v, sizeof v, "%d.%d.%d", MLP3DS_VERSION_MAJOR,
             MLP3DS_VERSION_MINOR, MLP3DS_VERSION_PATCH);
    CHECK(strcmp(v, MLP3DS_VERSION) == 0);
}

int main(void)
{
    test_version();
    test_leaves();
    test_errors_stick();
    test_bad_second_input();
    test_backward_leaf_loss();
    test_grad_matmul();
    test_grad_add_bias();
    test_activation_values();
    test_grad_activations();
    test_grad_softmax();
    test_grad_mlp();
    test_softmax_xent_labels();
    test_mse();
    test_mse_learns_line();
    test_set_batch();
    test_learns_xor();
    test_adam_learns_xor();
    test_save_load();
    test_save_load_mem();
    test_copy_params();
    test_argmax();
    test_bytes();

    if (failures) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    puts("all tests passed");
    return 0;
}
