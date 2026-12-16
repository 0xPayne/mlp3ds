#include <citro2d.h>
#include <stdarg.h>
#include <stdio.h>

#include "ui.h"

/* The palette of the other two apps, so the three look like one family. */
#define BG     C2D_Color32(0x1e, 0x1e, 0x2e, 0xff)
#define PANEL  C2D_Color32(0x31, 0x32, 0x44, 0xff)
#define RULE   C2D_Color32(0x45, 0x47, 0x5a, 0xff)
#define TEXT   C2D_Color32(0xcd, 0xd6, 0xf4, 0xff)
#define DIM    C2D_Color32(0x7f, 0x84, 0x9c, 0xff)
#define ACCENT C2D_Color32(0x89, 0xb4, 0xfa, 0xff)
#define BEST   C2D_Color32(0xa6, 0xe3, 0xa1, 0xff)
#define PINK   C2D_Color32(0xf5, 0xc2, 0xe7, 0xff)

static C2D_TextBuf text_buf;

void ui_init(void)
{
    text_buf = C2D_TextBufNew(1024);
}

void ui_exit(void)
{
    C2D_TextBufDelete(text_buf);
}

static void text(float x, float y, float size, u32 color, u32 flags, const char *fmt, ...)
{
    char s[96];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(s, sizeof s, fmt, ap);
    va_end(ap);
    C2D_Text t;
    C2D_TextParse(&t, text_buf, s);
    C2D_TextOptimize(&t);
    C2D_DrawText(&t, C2D_WithColor | flags, x, y, 0.5f, size, size, color);
}

void ui_draw_top(C3D_RenderTarget *target, const ui_state *s)
{
    C2D_TextBufClear(text_buf);
    C2D_TargetClear(target, BG);
    C2D_SceneBegin(target);

    for (float y = 4; y < PADDLE_FIELD_H; y += 16)
        C2D_DrawRectSolid(PADDLE_FIELD_W / 2 - 1, y, 0.5f, 2, 8, RULE);
    text(PADDLE_FIELD_W / 2 - 24, 8, 0.8f, TEXT, C2D_AlignRight, "%d", s->you);
    text(PADDLE_FIELD_W / 2 + 24, 8, 0.8f, TEXT, 0, "%d", s->cpu);
    text(PADDLE_FIELD_W / 2 - 24, 36, 0.4f, ACCENT, C2D_AlignRight, "You");
    text(PADDLE_FIELD_W / 2 + 24, 36, 0.4f, PINK, 0, "CPU");

    C2D_DrawRectSolid(PADDLE_PLAYER_X - PADDLE_WIDTH, s->player_y - PADDLE_HEIGHT / 2, 0.5f,
                      PADDLE_WIDTH, PADDLE_HEIGHT, ACCENT);
    C2D_DrawRectSolid(PADDLE_CPU_X, s->cpu_y - PADDLE_HEIGHT / 2, 0.5f,
                      PADDLE_WIDTH, PADDLE_HEIGHT, PINK);

    /* Where the CPU expects the ball, at the screen's edge. */
    if (s->guess >= 0) {
        float x = PADDLE_FIELD_W - 2, y = s->guess;
        C2D_DrawTriangle(x, y - 6, PINK, x, y + 6, PINK, x - 8, y, PINK, 0.5f);
    }

    const char *big = NULL, *small = "";
    char line[80] = "";
    u32 color = TEXT;
    switch (s->show) {
    case SHOW_START:
        big = "Press A to serve";
        small = "The CPU learns where your shots land";
        break;
    case SHOW_PLAY:
        break;
    case SHOW_POINT_YOU:
        big = "Your point";
        snprintf(line, sizeof line, "The CPU guessed %.0f pixels off",
                 s->history ? s->misses[s->history - 1] : 0.0f);
        small = line;
        color = BEST;
        break;
    case SHOW_POINT_CPU:
        big = "CPU's point";
        small = "Hit with a paddle end for a steeper shot";
        break;
    case SHOW_FORGOT:
        big = "Forgotten";
        small = "The CPU starts again from nothing";
        color = ACCENT;
        break;
    }
    if (big) {
        text(PADDLE_FIELD_W / 2, 96, 0.8f, color, C2D_AlignCenter, "%s", big);
        text(PADDLE_FIELD_W / 2, 130, 0.45f, DIM, C2D_AlignCenter, "%s", small);
    }
    /* Last, because a circle changes citro2d's drawing state. */
    if (s->show == SHOW_PLAY)
        C2D_DrawCircleSolid(s->ball.x, s->ball.y, 0.5f, PADDLE_BALL / 2, TEXT);
}

void ui_draw_bottom(C3D_RenderTarget *target, const ui_state *s)
{
    C2D_TargetClear(target, BG);
    C2D_SceneBegin(target);
    text(12, 8, 0.45f, TEXT, 0, "How far off the CPU was");
    text(308, 8, 0.45f, DIM, C2D_AlignRight, "slowest frame %.1f ms", s->slowest_ms);

    /* One bar per rally, green when the CPU hit the ball back. The line is
     * how far off a guess can be for the paddle to still reach. */
    const float x0 = 10, y0 = 30, w = 300, h = 116, range = PADDLE_FIELD_H / 2;
    C2D_DrawRectSolid(x0, y0, 0.5f, w, h, PANEL);
    if (s->history) {
        float reach = y0 + h - PADDLE_REACH / range * h;
        C2D_DrawRectSolid(x0, reach, 0.5f, w, 1, DIM);
        text(x0 + w - 6, reach - 16, 0.4f, DIM, C2D_AlignRight, "paddle's reach");
        float bw = w / UI_HISTORY;
        for (int i = 0; i < s->history; i++) {
            float miss = s->misses[i] < range ? s->misses[i] : range;
            float bh = miss / range * (h - 2) + 1;
            C2D_DrawRectSolid(x0 + i * bw + 1, y0 + h - bh, 0.5f, bw - 2, bh,
                              s->caught[i] ? BEST : PINK);
        }
    } else {
        text(x0 + w / 2, y0 + h / 2 - 9, 0.45f, DIM, C2D_AlignCenter,
             "Each ball you hit back adds a bar");
    }

    /* Training after each rally. */
    float by = 172;
    if (s->rallies) {
        text(x0 + 6, y0 + 4, 0.4f, DIM, 0, "%d rallies learned", s->rallies);
        text(12, by - 18, 0.45f, TEXT, 0, "Learning");
        text(308, by - 18, 0.45f, DIM, C2D_AlignRight, "step %d of %d   loss %.3f",
             s->step, s->steps, s->loss);
    } else {
        text(12, by - 18, 0.45f, DIM, 0, "Learning starts after your first return");
    }
    C2D_DrawRectSolid(x0, by, 0.5f, w, 6, PANEL);
    if (s->rallies && s->steps)
        C2D_DrawRectSolid(x0, by, 0.5f, w * s->step / s->steps, 6, ACCENT);

    C2D_DrawRectSolid(0, 196, 0.5f, 320, 1, RULE);
    text(160, 210, 0.45f, DIM, C2D_AlignCenter, "Circle pad or D-pad move    Y forget    START quit");
}
