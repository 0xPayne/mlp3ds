/*
 * Drawing for the gesture example. main.c fills a ui_state each frame and
 * ui.c draws it with citro2d, reading nothing else.
 */
#ifndef UI_H
#define UI_H

#include <citro2d.h>

#include "gesture.h"

typedef enum {
    SHOW_HINT,       /* nothing done yet, or nothing since the last change */
    SHOW_TEACHING,   /* A is held */
    SHOW_TESTING,    /* B is held */
    SHOW_TAUGHT,     /* an example was added */
    SHOW_GESTURE,    /* a test matched a gesture */
    SHOW_UNKNOWN,    /* a test was far from every taught example */
    SHOW_STILL,      /* the console barely turned */
    SHOW_SHORT,      /* the button was let go too soon */
    SHOW_LEARNING,   /* a test before any weights were ready */
} ui_show;

typedef struct {
    ui_show show;
    int     gesture;       /* taught, or matched, or nearest when unknown */
    float   p, distance, peak;
    int     teaching;      /* the card LEFT and RIGHT pick */
    int     counts[GESTURE_CLASSES];
    int     ready;         /* every gesture has enough examples to train */
    int     step, steps;   /* progress of the current training round */
    float   loss;
    const gesture_example *trace;   /* the recording, or the last one */
    float   slowest_ms;    /* slowest frame in the last second */
    float   seconds;       /* for the animation */
} ui_state;

void ui_init(void);
void ui_exit(void);
/* Each clears its screen, colour and depth, and draws it. Inside
 * C3D_FrameBegin and C3D_FrameEnd. */
void ui_draw_top(C3D_RenderTarget *target, const ui_state *s);      /* 400 x 240 */
void ui_draw_bottom(C3D_RenderTarget *target, const ui_state *s);   /* 320 x 240 */

#endif
