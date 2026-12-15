/*
 * Gesture recognition from gyroscope readings, with no 3DS code, so the PC
 * tests in tests/test_gesture.c run the same code the console does.
 */
#ifndef GESTURE_H
#define GESTURE_H

#include <stdint.h>

#include "mlp3ds.h"

#define GESTURE_FRAMES_MAX 120   /* 2 seconds at 60 frames a second */
#define GESTURE_FRAMES_MIN 15
#define GESTURE_CLASSES    3
#define GESTURE_STEPS      20    /* each recording is resampled to this many */
#define GESTURE_FEATURES   (GESTURE_STEPS * 3)

/* One recording: the rotation rate around x, y and z on each frame, in the
 * gyroscope's own units. */
typedef struct {
    float rate[GESTURE_FRAMES_MAX][3];
    int   frames;
    int   label;
} gesture_example;

typedef struct {
    mlp_graph *g;
    int        x, y, probs, loss;
    int        batch;
} gesture_net;

/* 60 features, then 32 ReLU units, then a softmax over the gestures.
 * 0 on success, -1 if the graph could not be built. */
int gesture_net_build(gesture_net *net, int batch, uint32_t seed);

/* Frames [start, end) of e resampled to GESTURE_STEPS and divided by their
 * RMS, so the size of the gesture and the gyroscope's units drop out. */
void gesture_features(const gesture_example *e, int start, int end, float *out);

/* Whether every gesture has at least two examples to learn from. */
int gesture_ready(const gesture_example *ex, int count);

/* One Adam step on a batch drawn from ex, each example with up to a tenth
 * trimmed off either end so the network sees gestures started early or late.
 * Returns the batch's loss. */
float gesture_train_step(gesture_net *net, const gesture_example *ex, int count,
                         uint32_t *rng);

/* The most likely gesture for e, and its probability in *p, from a net built
 * with a batch of 1. */
int gesture_classify(gesture_net *net, const gesture_example *e, float *p);

#endif
