/*
 * A paddle game where the CPU learns where the ball will reach its side.
 * It knows no physics: it watches each rally and fits a network with
 * mlp_mse, from the ball's launch to the height where the ball arrived.
 * No 3DS calls, so tests/test_paddle.c runs it on a PC.
 */
#ifndef PADDLE_H
#define PADDLE_H

#include "mlp3ds.h"

#define PADDLE_FIELD_W  400.0f   /* the top screen */
#define PADDLE_FIELD_H  240.0f
#define PADDLE_HEIGHT   44.0f
#define PADDLE_WIDTH    6.0f
#define PADDLE_BALL     6.0f
#define PADDLE_PLAYER_X 20.0f    /* the inner edge of each paddle */
#define PADDLE_CPU_X    380.0f
#define PADDLE_SPEED    5.0f     /* the ball's horizontal speed, pixels a frame */
#define PADDLE_CPU_MOVE 3.0f     /* how far the CPU paddle moves in a frame */
#define PADDLE_EXAMPLES 64       /* rallies it remembers, also the batch */
#define PADDLE_STEPS    200      /* Adam steps after each new rally */

typedef struct {
    float x, y, vx, vy;          /* y is the ball's centre */
} paddle_ball;

typedef struct {
    mlp_graph *g;
    int        in, target, pred, loss;
    float      launches[PADDLE_EXAMPLES][2];
    float      landings[PADDLE_EXAMPLES];
    int        count, next;      /* examples held, and the slot to write */
} paddle_net;

/* Moves the ball one frame and bounces it off the top and bottom. */
void paddle_ball_step(paddle_ball *b);
/* Sends the ball back from a paddle centred at paddle_y. Hitting near an
 * end sends it off at a steeper angle. */
void paddle_hit(paddle_ball *b, float paddle_y);
/* Where the ball's centre will be when it reaches the CPU paddle. The
 * answer the network learns. The game never calls it. */
float paddle_landing(paddle_ball b);

/* 0, or -1 when the graph could not be built. */
int   paddle_net_build(paddle_net *n, uint32_t seed);
void  paddle_net_free(paddle_net *n);
/* The CPU's guess of paddle_landing for a ball just launched, kept on
 * the field. */
float paddle_predict(paddle_net *n, const paddle_ball *launch);
/* Adds a rally: the ball at launch, and the height it reached. */
void  paddle_remember(paddle_net *n, const paddle_ball *launch, float landed_y);
/* One Adam step on every rally held. Returns the loss. */
float paddle_train_step(paddle_net *n);

#endif
