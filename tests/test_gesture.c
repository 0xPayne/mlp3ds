/*
 * Trains the gesture example's network on made-up gyroscope recordings, five
 * of each gesture as a player would teach it, and checks it recognizes new
 * ones, and turns down motions it was never taught.
 *
 * Every motion peaks at 100 to 400 degrees a second, at a random speed, with
 * drift and noise. Taught, as the example's cards show them: Nod, away and
 * back around x; Shake, back and forth twice around y; Steer, away and back
 * around z. Never taught: one-way turns around z and x, a single shake, a
 * diagonal turn, and a nod towards you instead of away. Like a player's, the
 * motions keep an uneven tempo, wobble on the other axes, and a shake swings
 * one and a half to two and a half times. Moving the console without turning
 * it gives only drift and noise, which gesture_peak must tell apart.
 */
#include <math.h>
#include <stdio.h>

#include "gesture.h"

#define TEACH  5
#define TEST   60
#define STEPS  300
#define MOVED  -1   /* a kind: moved, not turned */
#define KINDS  8    /* 0 to 2 taught, 3 to 7 not */

#ifndef SEED
#define SEED 7   /* make build/test_gesture CFLAGS=-DSEED=n tries other recordings */
#endif

static uint32_t rng = SEED;

static float uniform(float lo, float hi)
{
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return lo + (hi - lo) * (rng >> 8) * (1.0f / 16777216.0f);
}

static void record(gesture_example *e, int kind)
{
    const float pi = 3.14159265f;
    float size = kind == MOVED ? 0.0f : uniform(100, 400), bias[3], wobble[3];
    e->frames = (int)uniform(40, GESTURE_FRAMES_MAX);
    e->label = kind < GESTURE_CLASSES ? kind : -1;
    for (int c = 0; c < 3; c++) {
        bias[c] = uniform(-5, 5);
        wobble[c] = uniform(-0.3f, 0.3f);   /* no turn is around one axis only */
    }
    /* Nobody keeps an even tempo, or shakes the same number of times. */
    float hurry = uniform(-0.6f, 0.6f), shakes = uniform(1.5f, 2.5f);
    /* A is pressed a moment before the motion and let go a moment after. */
    int lead = (int)uniform(0, e->frames / 4), tail = (int)uniform(0, e->frames / 4);
    int len = e->frames - lead - tail;
    for (int t = 0; t < e->frames; t++) {
        float *r = e->rate[t];
        for (int c = 0; c < 3; c++)   /* a hand is never quite still */
            r[c] = bias[c] + uniform(-3, 3);
        if (t < lead || t >= lead + len)
            continue;
        float s = (float)(t - lead) / (len - 1);
        s += hurry * s * (1 - s);
        float bump = size * sinf(pi * s), twist = size * sinf(2 * pi * s);
        for (int c = 0; c < 3; c++)   /* noise of up to 10 deg/s when moved */
            r[c] += uniform(-0.1f, 0.1f) * (kind == MOVED ? 100 : size);
        float v = 0;
        int axis = 0;
        switch (kind) {
        case 0: v = twist; axis = 0; break;                             /* Nod */
        case 1: v = size * sinf(2 * pi * shakes * s); axis = 1; break;  /* Shake */
        case 2: v = twist; axis = 2; break;                             /* Steer */
        case 3: v = bump; axis = 2; break;
        case 4: v = bump; axis = 0; break;
        case 5: v = twist; axis = 1; break;           /* one shake, not two */
        case 6: v = bump; axis = 0; wobble[1] = 1; break;   /* diagonal */
        case 7: v = -twist; axis = 0; break;          /* Nod, towards you */
        }
        for (int c = 0; c < 3; c++)
            r[c] += c == axis ? v : wobble[c] * v;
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

    /* A tap of the button records too few frames to name a gesture. */
    gesture_example tap = teach[0];
    for (int frames = 0; frames < GESTURE_FRAMES_MIN; frames++) {
        float p;
        tap.frames = frames;
        if (gesture_classify(&infer, &tap, &p) != -1
            || gesture_distance(teach, GESTURE_CLASSES * TEACH, &tap, 0)
               <= GESTURE_MAX_DISTANCE) {
            fprintf(stderr, "a recording of %d frames was named\n", frames);
            return 1;
        }
    }

    uint32_t seed = 3;
    float loss = 0;
    for (int step = 0; step < STEPS; step++)
        loss = gesture_train_step(&train, teach, GESTURE_CLASSES * TEACH, &seed);

    /* The trained weights reach the batch-1 net the way the 3DS example
     * hands them over from its training thread. */
    if (mlp_copy_params(infer.g, train.g)) {
        fprintf(stderr, "weight handoff failed\n");
        return 1;
    }

    int right = 0, turned = 0, moved = 0, rejected = 0, passed[KINDS] = { 0 };
    float novel_p = 0;
    for (int i = 0; i < TEST; i++) {
        float p;
        record(&test, i % GESTURE_CLASSES);
        int guess = gesture_classify(&infer, &test, &p);
        right += guess == test.label
            && gesture_distance(teach, GESTURE_CLASSES * TEACH, &test, guess)
               <= GESTURE_MAX_DISTANCE;
        turned += gesture_peak(&test) >= GESTURE_MIN_TURN;

        record(&test, GESTURE_CLASSES + i % (KINDS - GESTURE_CLASSES));
        guess = gesture_classify(&infer, &test, &p);
        novel_p += p;
        int unknown = gesture_distance(teach, GESTURE_CLASSES * TEACH, &test, guess)
                      > GESTURE_MAX_DISTANCE;
        rejected += unknown;
        passed[GESTURE_CLASSES + i % (KINDS - GESTURE_CLASSES)] += !unknown;

        record(&test, MOVED);
        moved += gesture_peak(&test) < GESTURE_MIN_TURN;
    }
    printf("gesture: loss %.3f after %d steps, %d of %d taught gestures right, "
           "%d of %d untaught ones turned down (the network alone gave them p %.2f)\n",
           loss, STEPS, right, TEST, rejected, TEST, novel_p / TEST);
    for (int k = GESTURE_CLASSES; k < KINDS; k++)
        if (passed[k])
            printf("  untaught kind %d passed as a gesture %d times\n", k, passed[k]);
    if (turned != TEST || moved != TEST) {
        fprintf(stderr, "gesture_peak: %d of %d turns and %d of %d moves told apart\n",
                turned, TEST, moved, TEST);
        return 1;
    }
    mlp_free(train.g);
    mlp_free(infer.g);
    return right >= TEST * 9 / 10 && rejected >= TEST * 9 / 10 ? 0 : 1;
}
