/*
 * Draws digits as strokes, the way a stylus would, and checks that the
 * shipped weights read them. This tests the rasterizer against MNIST's look.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "digits.h"

#define MAX_POINTS 64

typedef struct {
    int          label;
    int          n;
    digits_point pts[MAX_POINTS];
} drawing;

/* Coordinates in a 100x100 canvas, y down, the way a touchscreen reports them. */
static const drawing drawings[] = {
    { 1, 2, { { 50, 10, 1 }, { 50, 90, 0 } } },
    { 7, 3, { { 20, 12, 1 }, { 80, 12, 0 }, { 42, 92, 0 } } },
    { 4, 5, { { 30, 10, 1 }, { 22, 60, 0 }, { 78, 60, 0 },
              { 62, 30, 1 }, { 62, 92, 0 } } },
    { 2, 6, { { 22, 28, 1 }, { 40, 10, 0 }, { 70, 12, 0 },
              { 76, 34, 0 }, { 20, 90, 0 }, { 82, 90, 0 } } },
    { 3, 7, { { 22, 14, 1 }, { 70, 12, 0 }, { 74, 32, 0 }, { 42, 48, 0 },
              { 76, 64, 0 }, { 68, 88, 0 }, { 20, 88, 0 } } },
    { 5, 6, { { 76, 10, 1 }, { 30, 10, 0 }, { 26, 46, 0 }, { 66, 44, 0 },
              { 70, 80, 0 }, { 24, 90, 0 } } },
};

static int add_ellipse(drawing *d, float cx, float cy, float rx, float ry, int start)
{
    for (int i = 0; i <= 24; i++) {
        float t = 2 * 3.14159265f * i / 24;
        d->pts[d->n++] = (digits_point){ cx + rx * sinf(t), cy - ry * cosf(t),
                                         start && i == 0 };
    }
    return d->n;
}

static int classify(mlp_graph *g, digits_net net, const drawing *d)
{
    mlp_set_batch(g, 1);
    digits_rasterize(d->pts, d->n, mlp_data(g, net.x));
    mlp_forward(g, net.probs);
    return mlp_argmax(g, net.probs, 0);
}

/*
 * Teach the net that a plus sign is a 7. It should read the plus as 7
 * afterwards and lose under one point of accuracy on MNIST.
 */
static int test_lesson(mlp_graph *g, digits_net net)
{
    enum { REPLAY = 2000 };
    digits_set lessons, test;
    if (digits_load(&lessons, "data/train-images-idx3-ubyte",
                    "data/train-labels-idx1-ubyte", REPLAY)
            || digits_load(&test, "data/t10k-images-idx3-ubyte",
                           "data/t10k-labels-idx1-ubyte", 2000)) {
        fprintf(stderr, "no MNIST in data/, run tools/fetch_mnist.sh\n");
        return 1;
    }
    drawing plus = { 7, 4, { { 50, 10, 1 }, { 50, 90, 0 }, { 10, 50, 1 }, { 90, 50, 0 } } };
    float before = digits_accuracy(g, net, &test);

    lessons.images = realloc(lessons.images, (REPLAY + 1) * DIGITS_PIXELS);
    lessons.labels = realloc(lessons.labels, REPLAY + 1);
    float pixels[DIGITS_PIXELS];
    digits_rasterize(plus.pts, plus.n, pixels);
    for (int p = 0; p < DIGITS_PIXELS; p++)
        lessons.images[REPLAY * DIGITS_PIXELS + p] = (uint8_t)(pixels[p] * 255 + 0.5f);
    lessons.labels[REPLAY] = 7;
    lessons.count = REPLAY + 1;

    int failures = 0;
    uint32_t rng = 1;
    if (classify(g, net, &plus) == 7) {
        fprintf(stderr, "plus already reads as 7, pick another drawing\n");
        failures++;
    }
    digits_lesson(g, net, &lessons, REPLAY, &rng);
    float after = digits_accuracy(g, net, &test);
    if (classify(g, net, &plus) != 7) {
        fprintf(stderr, "after one lesson the plus still does not read as 7\n");
        failures++;
    }
    if (before - after > 0.01f) {
        fprintf(stderr, "lesson cost %.2f points of accuracy\n", 100 * (before - after));
        failures++;
    }
    printf("lesson: accuracy %.2f%% -> %.2f%%\n", 100 * before, 100 * after);
    digits_free(&lessons);
    digits_free(&test);
    return failures;
}

int main(void)
{
    mlp_graph *g = mlp_new(1);
    digits_net net = digits_build(g, 32);
    if (mlp_load(g, "examples/3ds-digits/romfs/digits.mlp3")) {
        fprintf(stderr, "cannot load examples/3ds-digits/romfs/digits.mlp3\n");
        return 1;
    }

    drawing zero = { .label = 0 }, eight = { .label = 8 };
    add_ellipse(&zero, 50, 50, 26, 40, 1);
    add_ellipse(&eight, 50, 30, 18, 20, 1);
    add_ellipse(&eight, 50, 70, 22, 20, 1);

    int failures = 0, total = 0;
    const drawing *all[16];
    for (unsigned i = 0; i < sizeof drawings / sizeof *drawings; i++)
        all[total++] = &drawings[i];
    all[total++] = &zero;
    all[total++] = &eight;

    for (int i = 0; i < total; i++) {
        int got = classify(g, net, all[i]);
        if (got != all[i]->label) {
            fprintf(stderr, "drew %d, read %d\n", all[i]->label, got);
            failures++;
        }
    }
    if (!failures)
        printf("all %d drawings read correctly\n", total);
    failures += test_lesson(g, net);
    mlp_free(g);
    return failures ? 1 : 0;
}
