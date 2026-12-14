#include <math.h>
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

#define PEN 1.2f   /* stroke radius in output pixels */
#define FIT 20.0f  /* MNIST fits each digit's ink in a 20x20 box */

static float segment_distance(float px, float py, digits_point a, digits_point b)
{
    float dx = b.x - a.x, dy = b.y - a.y;
    float len2 = dx * dx + dy * dy;
    float t = len2 > 0.0f ? ((px - a.x) * dx + (py - a.y) * dy) / len2 : 0.0f;
    t = t < 0.0f ? 0.0f : t > 1.0f ? 1.0f : t;
    float ex = a.x + t * dx - px, ey = a.y + t * dy - py;
    return sqrtf(ex * ex + ey * ey);
}

typedef struct {
    float cx, cy;       /* drawing point that lands on (x, y) */
    float x, y;
    float scale;        /* output pixels per drawing unit */
} placement;

static digits_point place(digits_point p, placement at)
{
    p.x = (p.x - at.cx) * at.scale + at.x;
    p.y = (p.y - at.cy) * at.scale + at.y;
    return p;
}

/* Draw every segment with a soft edge, keeping the darkest value per pixel. */
static void draw(const digits_point *pts, int n, placement at, float *out)
{
    memset(out, 0, DIGITS_PIXELS * sizeof(float));
    for (int i = 0; i < n; i++) {
        digits_point b = place(pts[i], at);
        digits_point a = pts[i].start || i == 0 ? b : place(pts[i - 1], at);
        int x0 = (int)floorf(fminf(a.x, b.x) - PEN), x1 = (int)ceilf(fmaxf(a.x, b.x) + PEN);
        int y0 = (int)floorf(fminf(a.y, b.y) - PEN), y1 = (int)ceilf(fmaxf(a.y, b.y) + PEN);
        for (int y = y0 < 0 ? 0 : y0; y <= y1 && y < DIGITS_SIDE; y++)
            for (int x = x0 < 0 ? 0 : x0; x <= x1 && x < DIGITS_SIDE; x++) {
                float ink = PEN + 0.5f - segment_distance(x + 0.5f, y + 0.5f, a, b);
                ink = ink > 1.0f ? 1.0f : ink;
                if (ink > out[y * DIGITS_SIDE + x])
                    out[y * DIGITS_SIDE + x] = ink;
            }
    }
}

void digits_rasterize(const digits_point *pts, int n, float *out)
{
    float minx = INFINITY, miny = INFINITY, maxx = -INFINITY, maxy = -INFINITY;

    memset(out, 0, DIGITS_PIXELS * sizeof(float));
    if (n == 0)
        return;
    for (int i = 0; i < n; i++) {
        minx = fminf(minx, pts[i].x);
        maxx = fmaxf(maxx, pts[i].x);
        miny = fminf(miny, pts[i].y);
        maxy = fmaxf(maxy, pts[i].y);
    }

    /* Center the bounding box first, then move the center of mass there. */
    float size = fmaxf(fmaxf(maxx - minx, maxy - miny), 1.0f);
    placement at = { (minx + maxx) / 2, (miny + maxy) / 2,
                     DIGITS_SIDE / 2.0f, DIGITS_SIDE / 2.0f,
                     (FIT - 2 * PEN) / size };
    draw(pts, n, at, out);

    float mass = 0.0f, mx = 0.0f, my = 0.0f;
    for (int y = 0; y < DIGITS_SIDE; y++)
        for (int x = 0; x < DIGITS_SIDE; x++) {
            float v = out[y * DIGITS_SIDE + x];
            mass += v;
            mx += v * (x + 0.5f);
            my += v * (y + 0.5f);
        }
    at.x += DIGITS_SIDE / 2.0f - mx / mass;
    at.y += DIGITS_SIDE / 2.0f - my / mass;
    draw(pts, n, at, out);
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

static uint32_t next(uint32_t *rng)
{
    *rng ^= *rng << 13;
    *rng ^= *rng >> 17;
    *rng ^= *rng << 5;
    return *rng;
}

#define LESSON_STEPS  10
#define LESSON_REPEAT 8     /* rows of each batch given to the new sample */
#define LESSON_RATE   5e-4f /* higher forgets MNIST, lower does not learn */

void digits_lesson(mlp_graph *g, digits_net net, const digits_set *set,
                   int slot, uint32_t *rng)
{
    int order[net.batch];
    for (int step = 0; step < LESSON_STEPS; step++) {
        for (int i = 0; i < net.batch; i++) {
            order[i] = i < LESSON_REPEAT ? slot : (int)(next(rng) % (uint32_t)set->count);
        }
        digits_step(g, net, set, order, net.batch, LESSON_RATE);
    }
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
        int j = (int)(next(rng) % (uint32_t)(i + 1));
        int t = order[i];
        order[i] = order[j];
        order[j] = t;
    }
}
