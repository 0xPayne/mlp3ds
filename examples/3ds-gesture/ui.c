#include <citro2d.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>

#include "ui.h"

/* The digit demo's palette, so the two apps look like one family. */
#define BG     C2D_Color32(0x1e, 0x1e, 0x2e, 0xff)
#define PANEL  C2D_Color32(0x31, 0x32, 0x44, 0xff)
#define RULE   C2D_Color32(0x45, 0x47, 0x5a, 0xff)
#define TEXT   C2D_Color32(0xcd, 0xd6, 0xf4, 0xff)
#define DIM    C2D_Color32(0x7f, 0x84, 0x9c, 0xff)
#define ACCENT C2D_Color32(0x89, 0xb4, 0xfa, 0xff)
#define BEST   C2D_Color32(0xa6, 0xe3, 0xa1, 0xff)
#define PINK   C2D_Color32(0xf5, 0xc2, 0xe7, 0xff)
#define BODY   C2D_Color32(0x58, 0x5b, 0x70, 0xff)
#define SCREEN C2D_Color32(0x18, 0x18, 0x25, 0xff)
#define MATCH  C2D_Color32(0x5c, 0x7a, 0x62, 0xff)

#define PI     3.14159265f
#define CARD_W 124
#define CARD_H 160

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

static void outline(float x, float y, float w, float h, float t, u32 color)
{
    C2D_DrawRectSolid(x, y, 0.5f, w, t, color);
    C2D_DrawRectSolid(x, y + h - t, 0.5f, w, t, color);
    C2D_DrawRectSolid(x, y, 0.5f, t, h, color);
    C2D_DrawRectSolid(x + w - t, y, 0.5f, t, h, color);
}

/* The console icon is drawn in its own frame, centred on (0, 0). A pose
 * squashes, turns or tips that frame: away_y narrows the top edge, as when
 * the top tips away from you, and away_x narrows one side, as when the
 * console turns left or right. */
typedef struct {
    float cx, cy, sx, sy, c, s, away_y, away_x;
} frame;

static void at(const frame *f, float x, float y, float *ox, float *oy)
{
    float px = x * (1 + f->away_y * y / 40), py = y * (1 + f->away_x * x / 30);
    px *= f->sx;
    py *= f->sy;
    *ox = f->cx + px * f->c - py * f->s;
    *oy = f->cy + px * f->s + py * f->c;
}

static void box(const frame *f, float x, float y, float w, float h, u32 color)
{
    float x0, y0, x1, y1, x2, y2, x3, y3;
    at(f, x, y, &x0, &y0);
    at(f, x + w, y, &x1, &y1);
    at(f, x + w, y + h, &x2, &y2);
    at(f, x, y + h, &x3, &y3);
    C2D_DrawTriangle(x0, y0, color, x1, y1, color, x2, y2, color, 0.5f);
    C2D_DrawTriangle(x0, y0, color, x2, y2, color, x3, y3, color, 0.5f);
}

static void dot(const frame *f, float x, float y, float r, u32 color)
{
    float ox, oy;
    at(f, x, y, &ox, &oy);
    C2D_DrawEllipseSolid(ox - r * f->sx, oy - r * f->sy, 0.5f, 2 * r * f->sx, 2 * r * f->sy, color);
}

static void rounded(const frame *f, float x, float y, float w, float h, float r, u32 color)
{
    box(f, x + r, y, w - 2 * r, h, color);
    box(f, x, y + r, w, h - 2 * r, color);
    dot(f, x + r, y + r, r, color);
    dot(f, x + w - r, y + r, r, color);
    dot(f, x + r, y + h - r, r, color);
    dot(f, x + w - r, y + h - r, r, color);
}

static void console(const frame *f, u32 body, u32 detail)
{
    rounded(f, -27, -37, 54, 35, 4, body);           /* lid */
    box(f, -20, -32, 40, 24, SCREEN);                /* top screen */
    rounded(f, -27, 1, 54, 36, 4, body);             /* base */
    box(f, -15, 5, 30, 22, SCREEN);                  /* touchscreen */
    dot(f, -21, 10, 3.5f, detail);                   /* circle pad */
    dot(f, 21, 8, 1.6f, detail);                     /* X, A, B, Y */
    dot(f, 25, 12, 1.6f, detail);
    dot(f, 21, 16, 1.6f, detail);
    dot(f, 17, 12, 1.6f, detail);
}

static void head(float x, float y, float dx, float dy, u32 color)
{
    float n = sqrtf(dx * dx + dy * dy);
    dx /= n;
    dy /= n;
    C2D_DrawTriangle(x + 6 * dx, y + 6 * dy, color,
                     x - 3 * dx + 5 * dy, y - 3 * dy - 5 * dx, color,
                     x - 3 * dx - 5 * dy, y - 3 * dy + 5 * dx, color, 0.5f);
}

/* An elliptical arc from angle a0 to a1, with a head at the end, and at the
 * start too when both is set. */
static void arc(float cx, float cy, float rx, float ry, float a0, float a1, int both, u32 color)
{
    const int n = 24;
    float px = cx + rx * cosf(a0), py = cy + ry * sinf(a0);
    for (int i = 1; i <= n; i++) {
        float a = a0 + (a1 - a0) * i / n;
        float x = cx + rx * cosf(a), y = cy + ry * sinf(a);
        C2D_DrawLine(px, py, color, x, y, color, 2.5f, 0.5f);
        C2D_DrawCircleSolid(x, y, 0.5f, 1.25f, color);
        px = x;
        py = y;
    }
    if (both)
        head(cx + rx * cosf(a0), cy + ry * sinf(a0), rx * sinf(a0), -ry * cosf(a0), color);
    head(cx + rx * cosf(a1), cy + ry * sinf(a1), -rx * sinf(a1), ry * cosf(a1), color);
}

/* An arrow pointing away from you, into the screen: it narrows as it goes up,
 * like a road drawn in perspective. */
static void away(float cx, float y0, float y1, u32 color)
{
    C2D_DrawTriangle(cx - 4, y0, color, cx + 4, y0, color, cx + 1.5f, y1 + 5, color, 0.5f);
    C2D_DrawTriangle(cx - 4, y0, color, cx + 1.5f, y1 + 5, color, cx - 1.5f, y1 + 5, color, 0.5f);
    C2D_DrawTriangle(cx - 6, y1 + 6, color, cx + 6, y1 + 6, color, cx, y1, color, 0.5f);
}

/* The three gestures, each a motion people already know, with its own
 * rhythm: one nod, two quick shakes, one turn. Each card acts its gesture out
 * on a loop: the motion takes the first half of the loop, then it rests. */
#define LOOP 2.4f

typedef struct {
    const char *name, *how;
} look;

static const look looks[GESTURE_CLASSES] = {
    { "Nod",   "Tip the top away" },
    { "Shake", "Twist left, right" },
    { "Steer", "Turn like a wheel" },
};

static frame pose(int g, float cx, float cy, float seconds)
{
    float u = fmodf(seconds, LOOP) / (LOOP / 2);
    frame f = { cx, cy, 0.85f, 0.85f, 1, 0, 0, 0 };
    if (u >= 1)
        return f;
    if (g == 0) {                          /* away and back */
        float a = sinf(PI * u);
        f.sy *= cosf(0.7f * a);
        f.away_y = 0.3f * a;
    } else if (g == 1) {                   /* left, right, left, right */
        float a = sinf(4 * PI * u);
        f.sx *= cosf(0.6f * a);
        f.away_x = 0.3f * a;
    } else {                               /* clockwise and back */
        float a = 0.45f * sinf(PI * u);
        f.c = cosf(a);
        f.s = sinf(a);
    }
    return f;
}

static void card(const ui_state *s, int g)
{
    float x = 8 + g * (CARD_W + 6), y = 8, cx = x + CARD_W / 2, cy = y + 62;
    int matched = s->show == SHOW_GESTURE && s->gesture == g;
    int testing = s->show == SHOW_TESTING || s->show == SHOW_GESTURE
               || s->show == SHOW_UNKNOWN || s->show == SHOW_LEARNING;
    int picked = s->teaching == g && !testing;
    u32 lit = matched ? BEST : picked ? ACCENT : DIM;

    C2D_DrawRectSolid(x, y, 0.5f, CARD_W, CARD_H, PANEL);
    if (matched || picked)
        outline(x, y, CARD_W, CARD_H, 2, lit);

    frame f = pose(g, cx, cy, s->seconds);
    console(&f, matched ? MATCH : BODY, lit);
    if (g == 0)
        away(cx, cy - 34, cy - 54, lit);
    else if (g == 1)
        arc(cx, cy + 38, 34, 6, 0.0f, PI, 1, lit);
    else
        arc(cx, cy, 42, 42, 1.25f * PI, 1.75f * PI, 0, lit);

    text(cx, y + 108, 0.6f, matched || picked ? lit : TEXT, C2D_AlignCenter, "%s", looks[g].name);
    text(cx, y + 131, 0.4f, DIM, C2D_AlignCenter, "%s", looks[g].how);

    /* One dot per example, up to the five that feel right. */
    int n = s->counts[g];
    for (int k = 0; k < 5; k++) {
        float dx = cx - 20 + 10 * k, dy = y + 151;
        C2D_DrawCircleSolid(dx, dy, 0.5f, 3, k < n ? lit : RULE);
    }
    if (n > 5)
        text(cx + 30, y + 144, 0.4f, DIM, 0, "+%d", n - 5);
}

void ui_draw_top(C3D_RenderTarget *target, const ui_state *s)
{
    C2D_TextBufClear(text_buf);
    C2D_TargetClear(target, BG);
    C2D_SceneBegin(target);
    for (int g = 0; g < GESTURE_CLASSES; g++)
        card(s, g);

    const char *big = "", *name = looks[s->gesture].name;
    char small[80] = "";
    u32 color = TEXT;
    switch (s->show) {
    case SHOW_HINT:
        big = s->ready ? "Hold B and do a gesture" : "Teach each gesture 5 times";
        snprintf(small, sizeof small, s->ready ? "or keep teaching with A"
                 : "Pick one with the D-pad, hold A and move the console");
        break;
    case SHOW_TEACHING:
        big = looks[s->teaching].name;
        snprintf(small, sizeof small, "%s, then let go of A", looks[s->teaching].how);
        color = ACCENT;
        break;
    case SHOW_TESTING:
        big = "Watching...";
        snprintf(small, sizeof small, "Do a gesture, then let go of B");
        break;
    case SHOW_TAUGHT:
        big = "Got it";
        snprintf(small, sizeof small, "One more example of %s, at %.0f degrees a second",
                 name, s->peak);
        color = ACCENT;
        break;
    case SHOW_GESTURE:
        big = name;
        snprintf(small, sizeof small, "%.0f%% sure, distance %.1f from your examples",
                 100 * s->p, s->distance);
        color = BEST;
        break;
    case SHOW_UNKNOWN:
        big = "Not one I know";
        snprintf(small, sizeof small, "Closest is %s, but at distance %.1f", name, s->distance);
        break;
    case SHOW_STILL:
        big = "It hardly turned";
        snprintf(small, sizeof small, "The gyroscope sees turning, not moving (%.0f deg/s)",
                 s->peak);
        break;
    case SHOW_SHORT:
        big = "Too quick";
        snprintf(small, sizeof small, "Hold the button for the whole gesture");
        break;
    case SHOW_LEARNING:
        big = "Still learning";
        snprintf(small, sizeof small, "Try again in a moment");
        break;
    }
    text(200, 178, 0.8f, color, C2D_AlignCenter, "%s", big);
    text(200, 212, 0.45f, DIM, C2D_AlignCenter, "%s", small);
}

void ui_draw_bottom(C3D_RenderTarget *target, const ui_state *s)
{
    C2D_TargetClear(target, BG);
    C2D_SceneBegin(target);
    text(12, 8, 0.45f, TEXT, 0, "Gyroscope");
    text(308, 8, 0.45f, DIM, C2D_AlignRight, "slowest frame %.1f ms", s->slowest_ms);

    /* The recording so far, or the last one: degrees a second per axis. */
    const float x0 = 10, y0 = 30, w = 300, h = 116, mid = y0 + h / 2, range = 450;
    C2D_DrawRectSolid(x0, y0, 0.5f, w, h, PANEL);
    const gesture_example *e = s->trace;
    if (e && e->frames > 1) {
        for (int k = -1; k <= 1; k++)
            C2D_DrawRectSolid(x0, mid + k * (h / 2) * 200 / range, 0.5f, w, 1, k ? RULE : DIM);
        const u32 axis[3] = { ACCENT, BEST, PINK };
        for (int c = 0; c < 3; c++) {
            float px = 0, py = 0;
            for (int t = 0; t < e->frames; t++) {
                float v = fmaxf(-range, fminf(range, e->rate[t][c]));
                float x = x0 + w * t / (GESTURE_FRAMES_MAX - 1), y = mid - v / range * (h / 2 - 2);
                if (t)
                    C2D_DrawLine(px, py, axis[c], x, y, axis[c], 2, 0.5f);
                px = x;
                py = y;
            }
        }
        text(x0 + 6, y0 + 4, 0.4f, ACCENT, 0, "x");
        text(x0 + 18, y0 + 4, 0.4f, BEST, 0, "y");
        text(x0 + 30, y0 + 4, 0.4f, PINK, 0, "z");
        text(x0 + w - 6, y0 + 4, 0.4f, DIM, C2D_AlignRight, "200 deg/s");
    } else {
        text(x0 + w / 2, mid - 9, 0.45f, DIM, C2D_AlignCenter, "Hold A and move the console");
    }

    /* The training thread's progress. */
    float by = 172;
    if (s->ready) {
        text(12, by - 18, 0.45f, TEXT, 0, "Learning");
        text(308, by - 18, 0.45f, DIM, C2D_AlignRight, "step %d of %d   loss %.3f",
             s->step, s->steps, s->loss);
    } else {
        text(12, by - 18, 0.45f, DIM, 0, "Learning starts at %d examples of each",
             GESTURE_MIN_EXAMPLES);
    }
    C2D_DrawRectSolid(x0, by, 0.5f, w, 6, PANEL);
    if (s->ready && s->steps)
        C2D_DrawRectSolid(x0, by, 0.5f, w * s->step / s->steps, 6, ACCENT);

    C2D_DrawRectSolid(0, 196, 0.5f, 320, 1, RULE);
    text(160, 210, 0.45f, DIM, C2D_AlignCenter, "D-pad pick    A teach    B test    START quit");
}
