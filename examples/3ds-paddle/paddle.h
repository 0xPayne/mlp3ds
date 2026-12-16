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
#define PADDLE_REACH    ((PADDLE_HEIGHT + PADDLE_BALL) / 2)   /* a paddle hits the
                                 ball when their centres are this close */
#define PADDLE_CPU_MOVE 3.0f     /* how far the CPU paddle moves in a frame */
#define PADDLE_EXAMPLES 128      /* examples it remembers, two a rally */
#define PADDLE_BATCH    16       /* examples in each training step, picked at random,
                                    so a step costs the same however many it holds */
#define PADDLE_STEPS    400      /* Adam steps after each new rally */

typedef struct {
    float x, y, vx, vy;          /* y is the ball's centre */
} paddle_ball;

typedef struct {
    mlp_graph *g;
    int        in, target, pred, loss;
    float      launches[PADDLE_EXAMPLES][2];
    float      landings[PADDLE_EXAMPLES];
    int        count, next;      /* examples held, and the slot to write */
    uint32_t   rng;              /* picks each step's rallies */
} paddle_net;

typedef enum {
    PADDLE_FLYING,
    PADDLE_YOU_HIT,      /* your paddle sent the ball back */
    PADDLE_CPU_HIT,      /* the ball reached the CPU's side, and it hit back */
    PADDLE_CPU_MISSED,   /* the ball reached the CPU's side, and got past */
    PADDLE_POINT_YOU,    /* the ball left the screen on the CPU's side */
    PADDLE_POINT_CPU,    /* the ball left the screen on your side */
} paddle_event;

/* Moves the ball one frame, off the walls and the paddles. */
paddle_event paddle_play(paddle_ball *b, float player_y, float cpu_y);
/* Sends the ball back from a paddle centred at paddle_y. Hitting near an
 * end sends it off at a steeper angle. */
void paddle_hit(paddle_ball *b, float paddle_y);
/* Where the ball's centre will be when it reaches the CPU's side, for a
 * ball moving that way. The answer the network learns: the game never
 * calls it, and tests/test_paddle.c checks paddle_play agrees. */
float paddle_landing(paddle_ball b);

/* 0, or -1 when the graph could not be built. */
int   paddle_net_build(paddle_net *n, uint32_t seed);
void  paddle_net_free(paddle_net *n);
/* The CPU's guess of paddle_landing for a ball just launched, kept on
 * the field. */
float paddle_predict(paddle_net *n, const paddle_ball *launch);
/* Adds a rally, and its mirror image: the ball at launch, and the height
 * it reached. */
void  paddle_remember(paddle_net *n, const paddle_ball *launch, float landed_y);
/* One Adam step on up to PADDLE_BATCH examples held. Returns the loss. */
float paddle_train_step(paddle_net *n);

#endif
