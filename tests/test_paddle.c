/*
 * Plays rallies against the paddle example's CPU on a PC, and checks that
 * it learns to reach the ball: the share of launches whose landing it
 * predicts within half a paddle must rise from chance to nearly all.
 */
#include <math.h>
#include <stdio.h>

#include "paddle.h"

static uint32_t rng = 7;

static float uniform(float lo, float hi)
{
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return lo + (hi - lo) * (rng >> 8) * (1.0f / 16777216.0f);
}

/* A ball just sent back by the player's paddle, from anywhere along it. */
static paddle_ball launch(void)
{
    paddle_ball b = { PADDLE_PLAYER_X + PADDLE_BALL / 2,
                      uniform(PADDLE_BALL / 2, PADDLE_FIELD_H - PADDLE_BALL / 2), -1, 0 };
    paddle_hit(&b, b.y + uniform(-1, 1) * PADDLE_HEIGHT / 2);
    return b;
}

/* The share of 200 new launches the CPU would reach. */
static float catches(paddle_net *n)
{
    int caught = 0;
    for (int i = 0; i < 200; i++) {
        paddle_ball b = launch();
        caught += fabsf(paddle_predict(n, &b) - paddle_landing(b)) < PADDLE_HEIGHT / 2;
    }
    return caught / 200.0f;
}

int main(void)
{
    paddle_net n;
    if (paddle_net_build(&n, 1) != 0) {
        fprintf(stderr, "%s\n", mlp_error(n.g));
        return 1;
    }
    float before = catches(&n);
    int rallies = 0;
    float after = before;
    while (rallies < 100 && after < 0.9f) {
        for (int i = 0; i < 10; i++, rallies++) {
            paddle_ball b = launch();
            paddle_remember(&n, &b, paddle_landing(b));
            for (int step = 0; step < PADDLE_STEPS; step++)
                paddle_train_step(&n);
        }
        after = catches(&n);
        printf("  after %3d rallies, the CPU reaches %.0f%% of balls\n", rallies, 100 * after);
    }
    paddle_net_free(&n);
    printf("untrained %.0f%%, trained %.0f%% after %d rallies\n",
           100 * before, 100 * after, rallies);
    return before < 0.5f && after >= 0.9f ? 0 : 1;
}
