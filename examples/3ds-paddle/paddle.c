#include <math.h>
#include <string.h>

#include "paddle.h"

static void step(paddle_ball *b)
{
    const float top = PADDLE_BALL / 2, bottom = PADDLE_FIELD_H - PADDLE_BALL / 2;
    b->x += b->vx;
    b->y += b->vy;
    if (b->y < top) {
        b->y = 2 * top - b->y;
        b->vy = -b->vy;
    } else if (b->y > bottom) {
        b->y = 2 * bottom - b->y;
        b->vy = -b->vy;
    }
}

/* True on the one frame the ball's front edge crosses a paddle's face. */
static int reaches_you(const paddle_ball *b)
{
    float front = b->x - PADDLE_BALL / 2;
    return b->vx < 0 && front <= PADDLE_PLAYER_X && front - b->vx > PADDLE_PLAYER_X;
}

static int reaches_cpu(const paddle_ball *b)
{
    float front = b->x + PADDLE_BALL / 2;
    return b->vx > 0 && front >= PADDLE_CPU_X && front - b->vx < PADDLE_CPU_X;
}

void paddle_hit(paddle_ball *b, float paddle_y)
{
    float offset = (b->y - paddle_y) / (PADDLE_HEIGHT / 2);
    if (offset < -1)
        offset = -1;
    if (offset > 1)
        offset = 1;
    b->vx = b->vx > 0 ? -PADDLE_SPEED : PADDLE_SPEED;
    b->vy = 1.2f * PADDLE_SPEED * offset;
}

paddle_event paddle_play(paddle_ball *b, float player_y, float cpu_y)
{
    step(b);
    if (reaches_you(b) && fabsf(b->y - player_y) <= PADDLE_REACH) {
        b->x = PADDLE_PLAYER_X + PADDLE_BALL / 2;
        paddle_hit(b, player_y);
        return PADDLE_YOU_HIT;
    }
    if (reaches_cpu(b)) {
        if (fabsf(b->y - cpu_y) > PADDLE_REACH)
            return PADDLE_CPU_MISSED;
        b->x = PADDLE_CPU_X - PADDLE_BALL / 2;
        paddle_hit(b, cpu_y);
        return PADDLE_CPU_HIT;
    }
    if (b->x < 0)
        return PADDLE_POINT_CPU;
    if (b->x > PADDLE_FIELD_W)
        return PADDLE_POINT_YOU;
    return PADDLE_FLYING;
}

float paddle_landing(paddle_ball b)
{
    do
        step(&b);
    while (!reaches_cpu(&b));
    return b.y;
}

/* The launch height, and how far the ball would travel up or down on its
 * way across if there were no walls. Both in field heights, so near 1. */
static void features(const paddle_ball *b, float f[2])
{
    f[0] = b->y / PADDLE_FIELD_H;
    f[1] = b->vy / b->vx * (PADDLE_CPU_X - b->x) / PADDLE_FIELD_H;
}

int paddle_net_build(paddle_net *n, uint32_t seed)
{
    memset(n, 0, sizeof *n);
    n->rng = seed | 1;
    n->g = mlp_new(seed);
    n->in = mlp_input(n->g, PADDLE_BATCH, 2);
    n->target = mlp_input(n->g, PADDLE_BATCH, 1);
    int hidden = mlp_relu(n->g, mlp_dense(n->g, n->in, 64));
    n->pred = mlp_dense(n->g, hidden, 1);
    n->loss = mlp_mse(n->g, n->pred, n->target);
    return mlp_error(n->g) ? -1 : 0;
}

void paddle_net_free(paddle_net *n)
{
    mlp_free(n->g);
    n->g = NULL;
}

float paddle_predict(paddle_net *n, const paddle_ball *launch)
{
    mlp_set_batch(n->g, 1);
    features(launch, mlp_data(n->g, n->in));
    mlp_forward(n->g, n->pred);
    float y = mlp_data(n->g, n->pred)[0] * PADDLE_FIELD_H;
    const float top = PADDLE_BALL / 2, bottom = PADDLE_FIELD_H - PADDLE_BALL / 2;
    return y < top ? top : y > bottom ? bottom : y;
}

static void add(paddle_net *n, float height, float travel, float landing)
{
    n->launches[n->next][0] = height;
    n->launches[n->next][1] = travel;
    n->landings[n->next] = landing;
    n->next = (n->next + 1) % PADDLE_EXAMPLES;
    if (n->count < PADDLE_EXAMPLES)
        n->count++;
}

void paddle_remember(paddle_net *n, const paddle_ball *launch, float landed_y)
{
    float f[2], landing = landed_y / PADDLE_FIELD_H;
    features(launch, f);
    add(n, f[0], f[1], landing);
    /* The field is the same upside down, so each rally also teaches the
     * mirrored shot. */
    add(n, 1 - f[0], -f[1], 1 - landing);
}

float paddle_train_step(paddle_net *n)
{
    if (n->count == 0)
        return 0.0f;
    int rows = n->count < PADDLE_BATCH ? n->count : PADDLE_BATCH;
    float *in = mlp_data(n->g, n->in), *target = mlp_data(n->g, n->target);
    for (int i = 0; i < rows; i++) {
        int k = i;
        if (n->count > PADDLE_BATCH) {
            n->rng ^= n->rng << 13;
            n->rng ^= n->rng >> 17;
            n->rng ^= n->rng << 5;
            k = n->rng % n->count;
        }
        in[2 * i] = n->launches[k][0];
        in[2 * i + 1] = n->launches[k][1];
        target[i] = n->landings[k];
    }
    mlp_set_batch(n->g, rows);
    mlp_forward(n->g, n->loss);
    mlp_backward(n->g, n->loss);
    mlp_adam(n->g, 0.02f);
    return mlp_data(n->g, n->loss)[0];
}
