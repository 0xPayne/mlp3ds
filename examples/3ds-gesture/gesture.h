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
/* The gyroscope sees only turning. A recording that never turns faster than
 * this, in degrees a second, is noise to it: moving the console without
 * tilting it, or holding it still. */
#define GESTURE_MIN_TURN   60.0f
#define GESTURE_CLASSES    3
#define GESTURE_STEPS      20    /* each recording is resampled to this many */
#define GESTURE_FEATURES   (GESTURE_STEPS * 3)

/* One recording: the rotation rate around x, y and z on each frame, in
 * degrees a second. */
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

/* The frames of e where it turns at least this share of its fastest, so
 * the still moments before and after the motion do not count. */
#define GESTURE_MOTION 0.2f

/* The motion in e resampled to GESTURE_STEPS and divided by its RMS, so a
 * small and a large turn of the same shape look alike. 0 on success, or -1
 * and out unchanged if e has fewer than GESTURE_FRAMES_MIN frames or more
 * than GESTURE_FRAMES_MAX. */
int gesture_features(const gesture_example *e, float *out);

/* How far e is from the taught examples of gesture `label`: the RMS
 * difference between its features and those of the nearest one. Features
 * have an RMS of 1, so this is near 0 for another repeat of the gesture,
 * about 1.4 for a motion unlike any example and 2 for one done backwards.
 * INFINITY if gesture_features fails on e.
 * The network's p cannot say this: its probabilities always share 1 between
 * the gestures. */
float gesture_distance(const gesture_example *ex, int count,
                          const gesture_example *e, int label);
/* Above this, e differs from every example of the gesture the network
 * picked by as much as e itself measures, so it is not that gesture. */
#define GESTURE_MAX_DISTANCE 1.0f

/* The fastest turn in e, in degrees a second. */
float gesture_peak(const gesture_example *e);

/* Whether every gesture has GESTURE_MIN_EXAMPLES examples to learn from. */
#define GESTURE_MIN_EXAMPLES 2
int gesture_ready(const gesture_example *ex, int count);

/* One Adam step on a batch drawn from ex, each example with up to a tenth
 * trimmed off either end so the network sees gestures started early or late.
 * Every example in ex must be one gesture_features accepts. Returns the
 * batch's loss. */
float gesture_train_step(gesture_net *net, const gesture_example *ex, int count,
                         uint32_t *rng);

/* The most likely gesture for e, and its probability in *p, from a net built
 * with a batch of 1. -1 if gesture_features fails on e. */
int gesture_classify(gesture_net *net, const gesture_example *e, float *p);

#endif
