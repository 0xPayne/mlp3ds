/*
 * Draw a digit on the touchscreen and the network reads it. Tap the right
 * digit below the canvas to teach it your handwriting, or press X to train
 * a fresh network from scratch on MNIST.
 */
#include <3ds.h>
#include <citro2d.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "digits.h"

/* Leave most memory to the regular heap, which holds MNIST. */
u32 __ctru_linear_heap_size = 10 * 1024 * 1024;

#define BATCH        32
#define MAX_POINTS   1024
#define REPLAY       2000    /* MNIST samples mixed into every lesson */
#define MAX_TAUGHT   64
#define TEST_COUNT   1000
#define CANVAS_H     200
#define KEY_W        32      /* digit keys under the canvas */
#define BRUSH        7.0f
#define TRAIN_MS     28.0    /* training time per frame */
#define CURVE_LEN    150     /* even, so a full curve halves cleanly */
#define TALLY_STEPS  20      /* training steps per tally */

#define SHIPPED    "romfs:/digits.mlp3"
#define SAVE_DIR   "sdmc:/3ds/mlp3ds"
#define SAVE_PATH  SAVE_DIR "/digits.mlp3"
#define MNIST(f)   "romfs:/" f "-ubyte"

typedef enum { MODE_DRAW, MODE_TRAIN } app_mode;

typedef struct {
    float loss_sum;
    int   steps, correct, seen;
} tally;

/* The loss over the whole run: each point averages `stride` tallies. When
 * the curve fills up, neighbours merge and the stride doubles. */
typedef struct {
    float y[CURVE_LEN];
    int   n, stride;
    float sum;
    int   summed;
} loss_curve;

typedef struct {
    mlp_graph   *g;
    digits_net   net;
    app_mode     mode;
    uint32_t     rng;

    digits_point pts[MAX_POINTS];
    int          n_pts;
    int          drawing;      /* stylus went down on the canvas */
    float        pixels[DIGITS_PIXELS];
    float        probs[DIGITS_CLASSES];

    digits_set   lessons;      /* REPLAY MNIST samples, then the user's own */
    int          taught;
    digits_set   train, test;

    int         *order;
    int          cursor, epoch;
    tally        run;          /* since the last tally */
    loss_curve   curve;
    float        train_acc, test_acc, samples_per_sec;

    char         status[96];
} app;

static app a;
static C2D_TextBuf text_buf;

#define BG     C2D_Color32(0x1e, 0x1e, 0x2e, 0xff)
#define PANEL  C2D_Color32(0x31, 0x32, 0x44, 0xff)
#define PAPER  C2D_Color32(0xf5, 0xf0, 0xe6, 0xff)
#define INK    C2D_Color32(0x1e, 0x1e, 0x2e, 0xff)
#define TEXT   C2D_Color32(0xcd, 0xd6, 0xf4, 0xff)
#define DIM    C2D_Color32(0x7f, 0x84, 0x9c, 0xff)
#define ACCENT C2D_Color32(0x89, 0xb4, 0xfa, 0xff)
#define BEST   C2D_Color32(0xa6, 0xe3, 0xa1, 0xff)

static double ms_since(u64 tick)
{
    return (svcGetSystemTick() - tick) / CPU_TICKS_PER_MSEC;
}

static void say(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(a.status, sizeof a.status, fmt, ap);
    va_end(ap);
}

/* ---- the network ---- */

static void classify(void)
{
    if (a.n_pts == 0)
        return;
    mlp_set_batch(a.g, 1);
    digits_rasterize(a.pts, a.n_pts, a.pixels);
    memcpy(mlp_data(a.g, a.net.x), a.pixels, sizeof a.pixels);
    mlp_forward(a.g, a.net.probs);
    memcpy(a.probs, mlp_data(a.g, a.net.probs), sizeof a.probs);
}

static int new_network(uint32_t seed)
{
    mlp_free(a.g);
    a.g = mlp_new(seed);
    a.net = digits_build(a.g, BATCH);
    return mlp_error(a.g) ? -1 : 0;
}

static void save_weights(void)
{
    mkdir("sdmc:/3ds", 0777);
    mkdir(SAVE_DIR, 0777);
    if (mlp_save(a.g, SAVE_PATH))
        say("Could not save to " SAVE_PATH);
}

/* The first REPLAY training samples, with room after them for lessons. */
static int load_lessons(void)
{
    if (digits_load(&a.lessons, MNIST("train-images-idx3"),
                    MNIST("train-labels-idx1"), REPLAY))
        return -1;
    uint8_t *images = realloc(a.lessons.images, (REPLAY + MAX_TAUGHT) * DIGITS_PIXELS);
    uint8_t *labels = realloc(a.lessons.labels, REPLAY + MAX_TAUGHT);
    if (images)
        a.lessons.images = images;
    if (labels)
        a.lessons.labels = labels;
    return images && labels ? 0 : -1;
}

/* As much of MNIST as fits, keeping some memory free for everything else. */
static int load_training_set(void)
{
    for (int count = 60000; count >= 5000; count -= 5000) {
        if (digits_load(&a.train, MNIST("train-images-idx3"),
                        MNIST("train-labels-idx1"), count))
            continue;
        void *headroom = malloc(4 * 1024 * 1024);
        int *order = malloc(count * sizeof *order);
        if (headroom && order) {
            free(headroom);
            free(a.order);
            a.order = order;
            for (int i = 0; i < count; i++)
                a.order[i] = i;
            return 0;
        }
        free(headroom);
        free(order);
        digits_free(&a.train);
    }
    return -1;
}

static void teach(int label)
{
    if (a.mode == MODE_TRAIN) {
        say("Press X to stop training before teaching.");
        return;
    }
    if (a.n_pts == 0) {
        say("Draw a %d first, then tap %d.", label, label);
        return;
    }
    if (a.lessons.count == 0) {
        say("No MNIST in romfs, so lessons are off.");
        return;
    }
    int slot = REPLAY + a.taught % MAX_TAUGHT;
    for (int p = 0; p < DIGITS_PIXELS; p++)
        a.lessons.images[slot * DIGITS_PIXELS + p] = (uint8_t)(a.pixels[p] * 255 + 0.5f);
    a.lessons.labels[slot] = label;
    a.taught++;
    a.lessons.count = REPLAY + (a.taught < MAX_TAUGHT ? a.taught : MAX_TAUGHT);

    u64 start = svcGetSystemTick();
    digits_lesson(a.g, a.net, &a.lessons, slot, &a.rng);
    double ms = ms_since(start);
    classify();
    save_weights();
    say("Learned a %d in %.0f ms. Lessons so far: %d.", label, ms, a.taught);
}

static void start_training(void)
{
    if (a.train.count == 0) {
        say("Loading MNIST...");
        if (load_training_set()) {
            say("Not enough memory for MNIST.");
            return;
        }
    }
    if (new_network((uint32_t)svcGetSystemTick())) {
        say("Out of memory for the network.");
        return;
    }
    a.mode = MODE_TRAIN;
    a.cursor = a.train.count;
    a.epoch = 0;
    a.curve = (loss_curve){ .stride = 1 };
    a.train_acc = a.test_acc = 0;
    memset(&a.run, 0, sizeof a.run);
    say("Training from scratch on %d MNIST digits.", a.train.count);
}

static void stop_training(void)
{
    a.mode = MODE_DRAW;
    save_weights();
    say("Stopped after %d epochs. Weights saved.", a.epoch);
}

/* Train until this frame's time is used up. */
static void curve_add(loss_curve *c, float loss)
{
    c->sum += loss;
    if (++c->summed < c->stride)
        return;
    c->y[c->n++] = c->sum / c->stride;
    c->sum = 0.0f;
    c->summed = 0;
    if (c->n == CURVE_LEN) {
        for (int i = 0; i < CURVE_LEN / 2; i++)
            c->y[i] = (c->y[2 * i] + c->y[2 * i + 1]) / 2;
        c->n = CURVE_LEN / 2;
        c->stride *= 2;
    }
}

static void train_frame(void)
{
    u64 start = svcGetSystemTick();
    int samples = 0;

    while (ms_since(start) < TRAIN_MS) {
        if (a.cursor + BATCH > a.train.count) {
            if (a.epoch > 0 && a.test.count)
                a.test_acc = digits_accuracy(a.g, a.net, &a.test);
            digits_shuffle(a.order, a.train.count, &a.rng);
            a.cursor = 0;
            a.epoch++;
        }
        const int *batch = a.order + a.cursor;
        a.run.loss_sum += digits_step(a.g, a.net, &a.train, batch, BATCH, 1e-3f);
        const float *probs = mlp_data(a.g, a.net.probs);
        for (int i = 0; i < BATCH; i++)
            a.run.correct += digits_argmax(probs + i * DIGITS_CLASSES)
                          == a.train.labels[batch[i]];
        a.run.seen += BATCH;
        a.run.steps++;
        a.cursor += BATCH;
        samples += BATCH;

        if (a.run.steps == TALLY_STEPS) {
            curve_add(&a.curve, a.run.loss_sum / a.run.steps);
            a.train_acc = (float)a.run.correct / a.run.seen;
            memset(&a.run, 0, sizeof a.run);
        }
    }
    a.samples_per_sec = samples / (ms_since(start) / 1000.0);
    classify();
}

/*
 * Time each part of a training step, and a single read, on this console.
 * Adam runs at rate 0: it does all its work but leaves the weights alone.
 */
static void benchmark(void)
{
    if (a.lessons.count < BATCH) {
        say("Benchmark needs MNIST in romfs.");
        return;
    }
    int order[BATCH];
    for (int i = 0; i < BATCH; i++)
        order[i] = i;

    enum { STEPS = 20, READS = 100 };
    u64 fwd = 0, bwd = 0, adam = 0;
    for (int i = 0; i < STEPS; i++) {
        digits_fill(a.g, a.net, &a.lessons, order, BATCH);
        u64 t0 = svcGetSystemTick();
        mlp_forward(a.g, a.net.loss);
        u64 t1 = svcGetSystemTick();
        mlp_backward(a.g, a.net.loss);
        u64 t2 = svcGetSystemTick();
        mlp_adam(a.g, 0.0f);
        fwd += t1 - t0;
        bwd += t2 - t1;
        adam += svcGetSystemTick() - t2;
    }
    double per_step = CPU_TICKS_PER_MSEC * STEPS;
    double step_ms = (fwd + bwd + adam) / per_step;

    u64 start = svcGetSystemTick();
    for (int i = 0; i < READS; i++) {
        digits_fill(a.g, a.net, &a.lessons, order + i % BATCH, 1);
        mlp_forward(a.g, a.net.probs);
    }
    say("fwd %.1f  bwd %.1f  adam %.1f ms  (%.0f/s)  read %.2f ms",
        fwd / per_step, bwd / per_step, adam / per_step,
        BATCH * 1000 / step_ms, ms_since(start) / READS);
    classify();
}

/* ---- input ---- */

static void clear_canvas(void)
{
    a.n_pts = 0;
    memset(a.pixels, 0, sizeof a.pixels);
    memset(a.probs, 0, sizeof a.probs);
}

static void handle_touch(u32 down, u32 held)
{
    touchPosition t;
    hidTouchRead(&t);

    if (down & KEY_TOUCH) {
        if (t.py >= CANVAS_H) {
            teach(t.px / KEY_W);
            return;
        }
        a.drawing = 1;
    }
    if (!(held & KEY_TOUCH)) {
        a.drawing = 0;
        return;
    }
    if (!a.drawing || a.n_pts == MAX_POINTS || t.py >= CANVAS_H)
        return;

    digits_point p = { t.px, t.py, (down & KEY_TOUCH) != 0 };
    if (!p.start && a.n_pts > 0) {
        float dx = p.x - a.pts[a.n_pts - 1].x, dy = p.y - a.pts[a.n_pts - 1].y;
        if (dx * dx + dy * dy < 4.0f)
            return;
    }
    a.pts[a.n_pts++] = p;
    classify();
}

/* ---- drawing ---- */

static void text(float x, float y, float size, u32 color, u32 flags, const char *fmt, ...)
{
    char s[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(s, sizeof s, fmt, ap);
    va_end(ap);

    C2D_Text t;
    C2D_TextParse(&t, text_buf, s);
    C2D_TextOptimize(&t);
    C2D_DrawText(&t, C2D_WithColor | flags, x, y, 0.5f, size, size, color);
}

static void draw_guess(void)
{
    int best = digits_argmax(a.probs);
    if (a.n_pts == 0) {
        text(100, 70, 1.0f, DIM, C2D_AlignCenter, "Draw a digit");
        text(100, 100, 0.6f, DIM, C2D_AlignCenter, "on the touchscreen");
        return;
    }
    text(100, 30, 4.0f, BEST, C2D_AlignCenter, "%d", best);
    text(100, 160, 0.8f, TEXT, C2D_AlignCenter, "%.0f%% sure", 100 * a.probs[best]);
}

static void draw_training(void)
{
    text(12, 8, 0.6f, TEXT, 0, "Epoch %d   %.0f digits/s", a.epoch, a.samples_per_sec);
    if (a.epoch > 1 && a.test.count)
        text(12, 28, 0.5f, DIM, 0, "train %.1f%%   test %.1f%%",
             100 * a.train_acc, 100 * a.test_acc);
    else
        text(12, 28, 0.5f, DIM, 0, "train %.1f%%   test after epoch 1",
             100 * a.train_acc);

    const float x0 = 12, y0 = 56, w = 176, h = 140;
    C2D_DrawRectSolid(x0, y0, 0.5f, w, h, PANEL);
    text(x0 + 4, y0 + 2, 0.45f, DIM, 0, "loss");
    float top = 0.0f;
    const float *y = a.curve.y;
    for (int i = 0; i < a.curve.n; i++)
        top = y[i] > top ? y[i] : top;
    for (int i = 1; i < a.curve.n; i++) {
        float xa = x0 + w * (i - 1) / (CURVE_LEN - 1), xb = x0 + w * i / (CURVE_LEN - 1);
        float ya = y0 + h - h * y[i - 1] / top, yb = y0 + h - h * y[i] / top;
        C2D_DrawLine(xa, ya, ACCENT, xb, yb, ACCENT, 2.0f, 0.5f);
    }
}

static void draw_top(void)
{
    if (a.mode == MODE_TRAIN)
        draw_training();
    else
        draw_guess();

    int best = digits_argmax(a.probs);
    for (int d = 0; d < DIGITS_CLASSES; d++) {
        float y = 10 + d * 17;
        text(206, y - 2, 0.5f, TEXT, 0, "%d", d);
        C2D_DrawRectSolid(220, y, 0.5f, 90, 11, PANEL);
        C2D_DrawRectSolid(220, y, 0.5f, 90 * a.probs[d], 11,
                          a.n_pts && d == best ? BEST : ACCENT);
    }

    const float px = 318, py = 10, cell = 2.8f;
    C2D_DrawRectSolid(px, py, 0.5f, cell * DIGITS_SIDE, cell * DIGITS_SIDE, INK);
    for (int i = 0; i < DIGITS_PIXELS; i++) {
        if (a.pixels[i] <= 0.0f)
            continue;
        u8 v = (u8)(a.pixels[i] * 255);
        C2D_DrawRectSolid(px + cell * (i % DIGITS_SIDE), py + cell * (i / DIGITS_SIDE),
                          0.5f, cell, cell, C2D_Color32(v, v, v, 0xff));
    }
    text(px + 39, py + 82, 0.4f, DIM, C2D_AlignCenter, "what it sees");

    text(200, 196, 0.45f, TEXT, C2D_AlignCenter, "%s", a.status);
    text(200, 220, 0.4f, DIM, C2D_AlignCenter,
         a.mode == MODE_TRAIN ? "X stop   B clear   START quit"
                              : "X train   Y reset   B clear   SELECT bench   START quit");
}

static void draw_bottom(void)
{
    C2D_DrawRectSolid(0, 0, 0.5f, 320, CANVAS_H, PAPER);
    for (int i = 0; i < a.n_pts; i++) {
        digits_point p = a.pts[i];
        if (!p.start && i > 0)
            C2D_DrawLine(a.pts[i - 1].x, a.pts[i - 1].y, INK, p.x, p.y, INK, 2 * BRUSH, 0.5f);
        C2D_DrawCircleSolid(p.x, p.y, 0.5f, BRUSH, INK);
    }
    if (a.n_pts == 0)
        text(160, 170, 0.5f, DIM, C2D_AlignCenter,
             a.mode == MODE_TRAIN ? "Draw to test the network as it learns."
                                  : "Wrong guess? Tap the right digit to teach it.");

    for (int d = 0; d < DIGITS_CLASSES; d++) {
        C2D_DrawRectSolid(d * KEY_W + 1, CANVAS_H + 1, 0.5f, KEY_W - 2, 240 - CANVAS_H - 2, PANEL);
        text(d * KEY_W + KEY_W / 2, CANVAS_H + 8, 0.7f, TEXT, C2D_AlignCenter, "%d", d);
    }
}

int main(void)
{
    gfxInitDefault();
    romfsInit();
    osSetSpeedupEnable(true);
    C3D_Init(C3D_DEFAULT_CMDBUF_SIZE);
    C2D_Init(8192);
    C2D_Prepare();
    C3D_RenderTarget *top = C2D_CreateScreenTarget(GFX_TOP, GFX_LEFT);
    C3D_RenderTarget *bottom = C2D_CreateScreenTarget(GFX_BOTTOM, GFX_LEFT);
    text_buf = C2D_TextBufNew(4096);

    a.rng = (uint32_t)svcGetSystemTick() | 1;
    if (new_network(1))
        say("Out of memory for the network.");
    else if (mlp_load(a.g, SAVE_PATH) == 0)
        say("Loaded your weights from the SD card.");
    else if (mlp_load(a.g, SHIPPED) == 0)
        say("Loaded the MNIST-trained weights.");
    else
        say("No weights found. Press X to train.");
    if (load_lessons())
        digits_free(&a.lessons);
    digits_load(&a.test, MNIST("t10k-images-idx3"), MNIST("t10k-labels-idx1"), TEST_COUNT);

    while (aptMainLoop()) {
        hidScanInput();
        u32 down = hidKeysDown(), held = hidKeysHeld();
        if (down & KEY_START)
            break;
        if (down & KEY_B)
            clear_canvas();
        if (down & KEY_X)
            a.mode == MODE_TRAIN ? stop_training() : start_training();
        if (a.mode == MODE_DRAW && (down & KEY_Y) && mlp_load(a.g, SHIPPED) == 0) {
            remove(SAVE_PATH);
            a.taught = 0;
            a.lessons.count = a.lessons.count ? REPLAY : 0;
            classify();
            say("Back to the MNIST-trained weights.");
        }
        if (a.mode == MODE_DRAW && (down & KEY_SELECT))
            benchmark();
        handle_touch(down, held);
        if (a.mode == MODE_TRAIN)
            train_frame();

        C3D_FrameBegin(C3D_FRAME_SYNCDRAW);
        C2D_TextBufClear(text_buf);
        C2D_TargetClear(top, BG);
        C2D_SceneBegin(top);
        draw_top();
        C2D_TargetClear(bottom, BG);
        C2D_SceneBegin(bottom);
        draw_bottom();
        C3D_FrameEnd(0);
    }

    if (a.mode == MODE_TRAIN)
        save_weights();
    mlp_free(a.g);
    C2D_TextBufDelete(text_buf);
    C2D_Fini();
    C3D_Fini();
    romfsExit();
    gfxExit();
    return 0;
}
