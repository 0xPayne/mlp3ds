/*
 * Trains the gesture example's network on made-up gyroscope recordings, four
 * of each gesture as a player would teach it, and checks it recognizes new
 * ones. The gestures: a turn around x, a turn around y, and a twist back and
 * forth around z, each peaking at 100 to 400 degrees a second, at a random
 * speed, with drift and noise. Moving the console without turning it gives
 * only the drift and noise, which gesture_peak must tell apart.
 */
#include <math.h>
#include <stdio.h>

#include "gesture.h"

#define TEACH 4
#define TEST  60
#define STEPS 300

static uint32_t rng = 7;

static float uniform(float lo, float hi)
{
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return lo + (hi - lo) * (rng >> 8) * (1.0f / 16777216.0f);
}

static void record(gesture_example *e, int label)
{
    const float pi = 3.14159265f;
    float size = uniform(100, 400), bias[3];
    e->frames = (int)uniform(40, GESTURE_FRAMES_MAX);
    e->label = label;
    for (int c = 0; c < 3; c++)
        bias[c] = uniform(-5, 5);
    for (int t = 0; t < e->frames; t++) {
        float s = (float)t / (e->frames - 1);
        for (int c = 0; c < 3; c++)
            e->rate[t][c] = bias[c] + uniform(-0.1f, 0.1f) * (label < 0 ? 100 : size);
        if (label < 0)
            continue;   /* moved, not turned: noise of up to 10 deg/s */
        if (label == 2)
            e->rate[t][2] += size * sinf(2 * pi * s);
        else
            e->rate[t][label] += size * sinf(pi * s);
    }
}

int main(void)
{
    static gesture_example teach[GESTURE_CLASSES * TEACH], test;
    for (int i = 0; i < GESTURE_CLASSES * TEACH; i++)
        record(&teach[i], i % GESTURE_CLASSES);

    gesture_net train, infer;
    if (gesture_net_build(&train, 16, 1) || gesture_net_build(&infer, 1, 2)) {
        fprintf(stderr, "build failed\n");
        return 1;
    }
    if (!gesture_ready(teach, GESTURE_CLASSES * TEACH) || gesture_ready(teach, 4)) {
        fprintf(stderr, "gesture_ready is wrong\n");
        return 1;
    }

    uint32_t seed = 3;
    float loss = 0;
    for (int step = 0; step < STEPS; step++)
        loss = gesture_train_step(&train, teach, GESTURE_CLASSES * TEACH, &seed);

    /* The trained weights reach the batch-1 net the way the 3DS example
     * hands them from its training thread. */
    static unsigned char weights[1 << 16];
    if (mlp_save_mem(train.g, weights, sizeof weights)
        || mlp_load_mem(infer.g, weights, mlp_save_size(infer.g))) {
        fprintf(stderr, "weight handoff failed\n");
        return 1;
    }

    int right = 0, turned = 0, moved = 0;
    for (int i = 0; i < TEST; i++) {
        float p;
        record(&test, i % GESTURE_CLASSES);
        right += gesture_classify(&infer, &test, &p) == test.label;
        turned += gesture_peak(&test) >= GESTURE_MIN_TURN;
        record(&test, -1);
        moved += gesture_peak(&test) < GESTURE_MIN_TURN;
    }
    if (turned != TEST || moved != TEST) {
        fprintf(stderr, "gesture_peak: %d of %d turns and %d of %d moves told apart\n",
                turned, TEST, moved, TEST);
        return 1;
    }
    printf("gesture: loss %.3f after %d steps, %d of %d new gestures right\n",
           loss, STEPS, right, TEST);
    mlp_free(train.g);
    mlp_free(infer.g);
    return right >= TEST * 9 / 10 ? 0 : 1;
}
