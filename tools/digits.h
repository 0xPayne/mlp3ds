/*
 * The handwritten digit classifier, shared by the host tools and the 3DS
 * app so that both build the same network and read the same weight file.
 */
#ifndef DIGITS_H
#define DIGITS_H

#include <stdint.h>

#include "mlp3ds.h"

#define DIGITS_SIDE    28
#define DIGITS_PIXELS  (DIGITS_SIDE * DIGITS_SIDE)
#define DIGITS_CLASSES 10
#define DIGITS_HIDDEN  128

typedef struct {
    int x, y;           /* inputs: pixels in [0, 1], one-hot labels */
    int probs, loss;
    int batch;          /* rows the inputs were built with */
} digits_net;

typedef struct {
    uint8_t *images;    /* count * DIGITS_PIXELS, 0 is background */
    uint8_t *labels;
    int      count;
} digits_set;

/* A point of a drawing. `start` begins a new stroke. */
typedef struct {
    float x, y;
    int   start;
} digits_point;

digits_net digits_build(mlp_graph *g, int batch);

/*
 * Render a drawing the way MNIST digits look: the strokes fit a 20x20 box,
 * the ink's center of mass sits at the center of the 28x28 frame, and edges
 * are anti-aliased. Writes DIGITS_PIXELS values in [0, 1].
 */
void digits_rasterize(const digits_point *pts, int n, float *out);

/* Load up to `max` samples from a pair of MNIST IDX files. */
int  digits_load(digits_set *set, const char *images, const char *labels, int max);
void digits_free(digits_set *set);

/* Copy samples order[0..n) into the net's inputs and set the batch to n. */
void digits_fill(mlp_graph *g, digits_net net, const digits_set *set,
                 const int *order, int n);
/* One Adam step on samples order[0..n). Returns the loss before the step. */
float digits_step(mlp_graph *g, digits_net net, const digits_set *set,
                  const int *order, int n, float lr);
/*
 * Learn sample `slot` of `set` without forgetting the rest. Each step trains
 * on a batch that repeats the sample and fills up with others from the set.
 */
void  digits_lesson(mlp_graph *g, digits_net net, const digits_set *set,
                    int slot, uint32_t *rng);
float digits_accuracy(mlp_graph *g, digits_net net, const digits_set *set);
int   digits_argmax(const float *probs);
void  digits_shuffle(int *order, int n, uint32_t *rng);

#endif
