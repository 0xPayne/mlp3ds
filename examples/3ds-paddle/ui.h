/*
 * Drawing for the paddle example. main.c fills a ui_state each frame and
 * ui.c draws it with citro2d, reading nothing else.
 */
#ifndef UI_H
#define UI_H

#include <citro2d.h>

#include "paddle.h"

#define UI_HISTORY 30   /* rallies shown on the bottom screen */

typedef enum {
    SHOW_START,      /* until A serves the first ball */
    SHOW_PLAY,
    SHOW_POINT_YOU,  /* the CPU missed */
    SHOW_POINT_CPU,  /* you missed */
    SHOW_FORGOT,     /* Y cleared what the CPU learned */
} ui_show;

typedef struct {
    ui_show     show;
    paddle_ball ball;
    float       player_y, cpu_y;   /* paddle centres */
    float       guess;             /* where the CPU expects the ball, or -1 */
    int         you, cpu;          /* points */
    float       misses[UI_HISTORY];   /* how far off each guess was, oldest first */
    int         caught[UI_HISTORY];   /* the CPU hit that ball back */
    int         history;
    int         rallies;           /* rallies the CPU learned from */
    int         step, steps;       /* progress of the current training round */
    float       loss;
    float       slowest_ms;        /* slowest frame in the last second */
} ui_state;

void ui_init(void);
void ui_exit(void);
/* Each clears its screen and draws it. Inside C3D_FrameBegin and
 * C3D_FrameEnd. */
void ui_draw_top(C3D_RenderTarget *target, const ui_state *s);      /* 400 x 240 */
void ui_draw_bottom(C3D_RenderTarget *target, const ui_state *s);   /* 320 x 240 */

#endif
