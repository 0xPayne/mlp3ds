/*
 * Trains the gesture example's network on made-up gyroscope recordings, four
 * of each gesture as a player would teach it, and checks it recognizes new
 * ones, and turns down motions it was never taught.
 *
 * Every motion peaks at 100 to 400 degrees a second, at a random speed, with
 * drift and noise. Taught, as the example's cards show them: Nod, away and
 * back around x; Shake, back and forth twice around y; Steer, away and back
 * around z. Never taught: one-way turns around z and x, a single shake, and a
 * diagonal turn. Moving the console without turning it gives only drift and
 * noise, which gesture_peak must tell apart.
 */
#include <math.h>
#include <stdio.h>

#include "gesture.h"

#define TEACH  4
#define TEST   60
#define STEPS  300
#define MOVED  -1   /* a kind: moved, not turned */
#define KINDS  7    /* 0 to 2 taught, 3 to 6 not */

static uint32_t rng = 7;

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
    float size = kind == MOVED ? 0.0f : uniform(100, 400), bias[3];
    e->frames = (int)uniform(40, GESTURE_FRAMES_MAX);
    e->label = kind < GESTURE_CLASSES ? kind : -1;
    for (int c = 0; c < 3; c++)
        bias[c] = uniform(-5, 5);
    for (int t = 0; t < e->frames; t++) {
        float s = (float)t / (e->frames - 1);
        float bump = size * sinf(pi * s), twist = size * sinf(2 * pi * s);
        float *r = e->rate[t];
        for (int c = 0; c < 3; c++)   /* noise of up to 10 deg/s when moved */
            r[c] = bias[c] + uniform(-0.1f, 0.1f) * (kind == MOVED ? 100 : size);
        switch (kind) {
        case 0: r[0] += twist; break;                    /* Nod */
        case 1: r[1] += size * sinf(4 * pi * s); break;  /* Shake */
        case 2: r[2] += twist; break;                    /* Steer */
        case 3: r[2] += bump; break;
        case 4: r[0] += bump; break;
        case 5: r[1] += twist; break;                    /* one shake, not two */
        case 6: r[0] += 0.7f * bump; r[1] += 0.7f * bump; break;
        }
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
     * hands them over from its training thread. */
    if (mlp_copy_params(infer.g, train.g)) {
        fprintf(stderr, "weight handoff failed\n");
        return 1;
    }

    int right = 0, turned = 0, moved = 0, rejected = 0;
    float novel_p = 0;
    for (int i = 0; i < TEST; i++) {
        float p;
        record(&test, i % GESTURE_CLASSES);
        int guess = gesture_classify(&infer, &test, &p);
        right += guess == test.label
            && gesture_strangeness(teach, GESTURE_CLASSES * TEACH, &test, guess)
               <= GESTURE_MAX_STRANGENESS;
        turned += gesture_peak(&test) >= GESTURE_MIN_TURN;

        record(&test, GESTURE_CLASSES + i % (KINDS - GESTURE_CLASSES));
        guess = gesture_classify(&infer, &test, &p);
        novel_p += p;
        rejected += gesture_strangeness(teach, GESTURE_CLASSES * TEACH, &test, guess)
                    > GESTURE_MAX_STRANGENESS;

        record(&test, MOVED);
        moved += gesture_peak(&test) < GESTURE_MIN_TURN;
    }
    printf("gesture: loss %.3f after %d steps, %d of %d taught gestures right, "
           "%d of %d untaught ones turned down (the network alone gave them p %.2f)\n",
           loss, STEPS, right, TEST, rejected, TEST, novel_p / TEST);
    if (turned != TEST || moved != TEST) {
        fprintf(stderr, "gesture_peak: %d of %d turns and %d of %d moves told apart\n",
                turned, TEST, moved, TEST);
        return 1;
    }
    mlp_free(train.g);
    mlp_free(infer.g);
    return right >= TEST * 9 / 10 && rejected >= TEST * 9 / 10 ? 0 : 1;
}
