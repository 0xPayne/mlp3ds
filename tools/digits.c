#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "digits.h"

digits_net digits_build(mlp_graph *g, int batch)
{
    digits_net net;
    net.batch = batch;
    net.x = mlp_input(g, batch, DIGITS_PIXELS);
    net.y = mlp_input(g, batch, DIGITS_CLASSES);
    int hidden = mlp_relu(g, mlp_dense(g, net.x, DIGITS_HIDDEN));
    int logits = mlp_dense(g, hidden, DIGITS_CLASSES);
    net.probs = mlp_softmax(g, logits);
    net.loss = mlp_softmax_xent(g, logits, net.y);
    return net;
}

/* IDX headers are big-endian u32: magic, count, then one per extra dimension. */
static int read_header(FILE *f, uint32_t magic, int dims, uint32_t *out)
{
    for (int i = 0; i <= dims; i++) {
        uint8_t b[4];
        if (fread(b, 4, 1, f) != 1)
            return 0;
        uint32_t x = (uint32_t)b[0] << 24 | b[1] << 16 | b[2] << 8 | b[3];
        if (i == 0 && x != magic)
            return 0;
        if (i > 0)
            out[i - 1] = x;
    }
    return 1;
}

int digits_load(digits_set *set, const char *images, const char *labels, int max)
{
    FILE *fi = fopen(images, "rb"), *fl = fopen(labels, "rb");
    uint32_t ih[3], lh[1];
    int ok = fi && fl
          && read_header(fi, 0x803, 3, ih) && read_header(fl, 0x801, 1, lh)
          && ih[0] == lh[0] && ih[1] == DIGITS_SIDE && ih[2] == DIGITS_SIDE;

    memset(set, 0, sizeof *set);
    if (ok) {
        set->count = (int)ih[0] < max ? (int)ih[0] : max;
        set->images = malloc((size_t)set->count * DIGITS_PIXELS);
        set->labels = malloc(set->count);
        ok = set->images && set->labels
          && fread(set->images, DIGITS_PIXELS, set->count, fi) == (size_t)set->count
          && fread(set->labels, 1, set->count, fl) == (size_t)set->count;
    }
    if (fi)
        fclose(fi);
    if (fl)
        fclose(fl);
    if (!ok)
        digits_free(set);
    return ok ? 0 : -1;
}

void digits_free(digits_set *set)
{
    free(set->images);
    free(set->labels);
    memset(set, 0, sizeof *set);
}

void digits_fill(mlp_graph *g, digits_net net, const digits_set *set,
                 const int *order, int n)
{
    float *x = mlp_data(g, net.x), *y = mlp_data(g, net.y);
    mlp_set_batch(g, n);
    memset(y, 0, (size_t)n * DIGITS_CLASSES * sizeof(float));
    for (int i = 0; i < n; i++) {
        const uint8_t *img = set->images + (size_t)order[i] * DIGITS_PIXELS;
        for (int p = 0; p < DIGITS_PIXELS; p++)
            x[i * DIGITS_PIXELS + p] = img[p] * (1.0f / 255.0f);
        y[i * DIGITS_CLASSES + set->labels[order[i]]] = 1.0f;
    }
}

float digits_step(mlp_graph *g, digits_net net, const digits_set *set,
                  const int *order, int n, float lr)
{
    digits_fill(g, net, set, order, n);
    mlp_forward(g, net.loss);
    mlp_backward(g, net.loss);
    mlp_adam(g, lr);
    return mlp_data(g, net.loss)[0];
}

float digits_accuracy(mlp_graph *g, digits_net net, const digits_set *set)
{
    int *order = malloc(net.batch * sizeof *order);
    int correct = 0;
    if (!order)
        return 0.0f;
    for (int start = 0; start < set->count; start += net.batch) {
        int n = set->count - start < net.batch ? set->count - start : net.batch;
        for (int i = 0; i < n; i++)
            order[i] = start + i;
        digits_fill(g, net, set, order, n);
        mlp_forward(g, net.probs);
        for (int i = 0; i < n; i++)
            correct += digits_argmax(mlp_data(g, net.probs) + i * DIGITS_CLASSES)
                    == set->labels[start + i];
    }
    free(order);
    return (float)correct / set->count;
}

int digits_argmax(const float *probs)
{
    int best = 0;
    for (int i = 1; i < DIGITS_CLASSES; i++)
        if (probs[i] > probs[best])
            best = i;
    return best;
}

void digits_shuffle(int *order, int n, uint32_t *rng)
{
    for (int i = n - 1; i > 0; i--) {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 17;
        *rng ^= *rng << 5;
        int j = (int)(*rng % (uint32_t)(i + 1));
        int t = order[i];
        order[i] = order[j];
        order[j] = t;
    }
}
