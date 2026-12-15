#include <math.h>
#include <string.h>

#include "gesture.h"

#define HIDDEN 32
#define RATE   0.01f

int gesture_net_build(gesture_net *net, int batch, uint32_t seed)
{
    mlp_graph *g = mlp_new(seed);
    net->g = g;
    net->batch = batch;
    net->x = mlp_input(g, batch, GESTURE_FEATURES);
    net->y = mlp_input(g, batch, GESTURE_CLASSES);
    int logits = mlp_dense(g, mlp_relu(g, mlp_dense(g, net->x, HIDDEN)), GESTURE_CLASSES);
    net->probs = mlp_softmax(g, logits);
    net->loss = mlp_softmax_xent(g, logits, net->y);
    return mlp_error(g) ? -1 : 0;
}

static float speed(const float *r)
{
    return sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
}

/* Frames [*start, *end) of e: from the first to the last that turns at
 * least GESTURE_MOTION of the peak. */
static void motion(const gesture_example *e, int *start, int *end)
{
    float least = GESTURE_MOTION * gesture_peak(e);
    int a = 0, b = e->frames;
    while (a < b - 2 && speed(e->rate[a]) < least)
        a++;
    while (b > a + 2 && speed(e->rate[b - 1]) < least)
        b--;
    *start = a;
    *end = b;
}

/* Frames [start, end) of e, resampled and divided by their RMS. */
static void resample(const gesture_example *e, int start, int end, float *out)
{
    float span = (float)(end - 1 - start), sum = 0.0f;
    for (int t = 0; t < GESTURE_STEPS; t++) {
        float pos = start + span * t / (GESTURE_STEPS - 1);
        int i = (int)pos;
        if (i >= end - 1)
            i = end - 2;
        float frac = pos - i;
        for (int c = 0; c < 3; c++) {
            float v = e->rate[i][c] + frac * (e->rate[i + 1][c] - e->rate[i][c]);
            out[t * 3 + c] = v;
            sum += v * v;
        }
    }
    float scale = 1.0f / (sqrtf(sum / GESTURE_FEATURES) + 1e-6f);
    for (int j = 0; j < GESTURE_FEATURES; j++)
        out[j] *= scale;
}

void gesture_features(const gesture_example *e, float *out)
{
    int start, end;
    motion(e, &start, &end);
    resample(e, start, end, out);
}

static float distance(const float *a, const float *b)
{
    float sum = 0.0f;
    for (int j = 0; j < GESTURE_FEATURES; j++)
        sum += (a[j] - b[j]) * (a[j] - b[j]);
    return sqrtf(sum);
}

/* The distance from f to the nearest example of label in ex, skipping
 * example `skip`. */
static float nearest(const gesture_example *ex, int count, const float *f,
                     int label, int skip)
{
    float best = INFINITY, g[GESTURE_FEATURES];
    for (int i = 0; i < count; i++) {
        if (ex[i].label != label || i == skip)
            continue;
        gesture_features(&ex[i], g);
        float d = distance(f, g);
        if (d < best)
            best = d;
    }
    return best;
}

float gesture_strangeness(const gesture_example *ex, int count,
                          const gesture_example *e, int label)
{
    float f[GESTURE_FEATURES], g[GESTURE_FEATURES], spread = 0.0f;
    int n = 0;
    for (int i = 0; i < count; i++) {
        if (ex[i].label != label)
            continue;
        gesture_features(&ex[i], g);
        float d = nearest(ex, count, g, label, i);
        if (d < INFINITY) {
            spread += d;
            n++;
        }
    }
    if (!n)
        return INFINITY;
    gesture_features(e, f);
    return nearest(ex, count, f, label, -1) / (spread / n + 1e-6f);
}

float gesture_peak(const gesture_example *e)
{
    float peak = 0.0f;
    for (int t = 0; t < e->frames; t++)
        if (speed(e->rate[t]) > peak)
            peak = speed(e->rate[t]);
    return peak;
}

int gesture_ready(const gesture_example *ex, int count)
{
    int seen[GESTURE_CLASSES] = { 0 };
    for (int i = 0; i < count; i++)
        seen[ex[i].label]++;
    for (int c = 0; c < GESTURE_CLASSES; c++)
        if (seen[c] < GESTURE_MIN_EXAMPLES)
            return 0;
    return 1;
}

static uint32_t next(uint32_t *rng)
{
    uint32_t x = *rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *rng = x;
}

float gesture_train_step(gesture_net *net, const gesture_example *ex, int count,
                         uint32_t *rng)
{
    float *x = mlp_data(net->g, net->x), *y = mlp_data(net->g, net->y);
    memset(y, 0, (size_t)net->batch * GESTURE_CLASSES * sizeof(float));
    for (int b = 0; b < net->batch; b++) {
        const gesture_example *e = &ex[next(rng) % count];
        int start, end;
        motion(e, &start, &end);
        int trim = (end - start) / 10 + 1;
        start += next(rng) % trim;
        end -= next(rng) % trim;
        resample(e, start, end, x + b * GESTURE_FEATURES);
        y[b * GESTURE_CLASSES + e->label] = 1.0f;
    }
    mlp_forward(net->g, net->loss);
    mlp_backward(net->g, net->loss);
    mlp_adam(net->g, RATE);
    return mlp_data(net->g, net->loss)[0];
}

int gesture_classify(gesture_net *net, const gesture_example *e, float *p)
{
    gesture_features(e, mlp_data(net->g, net->x));
    mlp_forward(net->g, net->probs);
    int best = mlp_argmax(net->g, net->probs, 0);
    *p = mlp_data(net->g, net->probs)[best];
    return best;
}
