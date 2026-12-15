/*
 * Teach the console gestures by moving it, then let it recognize them.
 *
 * A training thread runs at a lower priority than the main loop, so it uses
 * the time the main loop spends waiting for the screen and never delays a
 * frame. It trains its own graph and copies the weights into the main
 * loop's graph with mlp_copy_params.
 */
#include <3ds.h>
#include <citro2d.h>
#include <stdio.h>
#include <string.h>

#include "gesture.h"
#include "ui.h"

#define EXAMPLES_MAX 60
#define ROUND_STEPS  300   /* Adam steps after each new example */
#define BATCH        16

/* The training thread owns train. The main loop plays with infer, which the
 * training thread writes into, so both use it under the lock. */
static gesture_net train, infer;

/* Shared between the main loop and the training thread. The lock guards
 * the examples and infer. */
static struct {
    LightLock       lock;
    LightEvent      wake;
    gesture_example examples[EXAMPLES_MAX];
    int             count;
    int             trained;      /* infer has weights */
    volatile int    generation;   /* bumped by each new example */
    volatile int    quit;
    volatile int    step;         /* progress of the current round */
    volatile float  loss;
} shared;

/* The training thread's own copy, so it holds the lock only to copy. */
static gesture_example local[EXAMPLES_MAX];

static void publish(int step, float loss)
{
    LightLock_Lock(&shared.lock);
    mlp_copy_params(infer.g, train.g);
    shared.trained = 1;
    shared.step = step;
    shared.loss = loss;
    LightLock_Unlock(&shared.lock);
}

static void train_thread(void *arg)
{
    (void)arg;
    uint32_t rng = 12345;
    for (;;) {
        LightEvent_Wait(&shared.wake);
        if (shared.quit)
            break;
        LightLock_Lock(&shared.lock);
        int count = shared.count, generation = shared.generation;
        memcpy(local, shared.examples, count * sizeof local[0]);
        LightLock_Unlock(&shared.lock);
        if (!gesture_ready(local, count))
            continue;

        /* A new example stops the round, and the event it signals starts
         * the next one with that example included. */
        float loss = 0.0f;
        for (int step = 1; step <= ROUND_STEPS; step++) {
            if (shared.quit || shared.generation != generation)
                break;
            loss = gesture_train_step(&train, local, count, &rng);
            if (step % 25 == 0)
                publish(step, loss);
        }
    }
}

/* Raw gyroscope units per degree a second, from the console's calibration. */
static float raw_per_dps = 14.375f;

static void read_gyro(gesture_example *rec)
{
    if (rec->frames == GESTURE_FRAMES_MAX)
        return;
    angularRate r;
    hidGyroRead(&r);
    rec->rate[rec->frames][0] = r.x / raw_per_dps;
    rec->rate[rec->frames][1] = r.y / raw_per_dps;
    rec->rate[rec->frames][2] = r.z / raw_per_dps;
    rec->frames++;
}

static Thread worker;

/* Builds the networks and starts the training thread. NULL, or what failed. */
static const char *start(void)
{
    if (gesture_net_build(&train, BATCH, 1) || gesture_net_build(&infer, 1, 1))
        return "Could not build the networks.";
    LightLock_Init(&shared.lock);
    LightEvent_Init(&shared.wake, RESET_ONESHOT);

    s32 prio = 0x30;
    svcGetThreadPriority(&prio, CUR_THREAD_HANDLE);
    worker = threadCreate(train_thread, NULL, 64 * 1024, prio + 1, -2, false);
    if (!worker)
        return "Could not start the training thread.";

    float coefficient;
    if (R_SUCCEEDED(HIDUSER_GetGyroscopeRawToDpsCoefficient(&coefficient)) && coefficient > 0.0f)
        raw_per_dps = coefficient;
    return NULL;
}

/* What a finished recording means, with the result for the screen in ui. */
static void finish(gesture_example *rec, u32 button, ui_state *ui)
{
    ui->peak = gesture_peak(rec);
    if (rec->frames < GESTURE_FRAMES_MIN) {
        ui->show = SHOW_SHORT;
    } else if (ui->peak < GESTURE_MIN_TURN) {
        ui->show = SHOW_STILL;
    } else if (button == KEY_A) {
        ui->show = SHOW_TAUGHT;
        ui->gesture = rec->label = ui->teaching;
        LightLock_Lock(&shared.lock);
        if (shared.count < EXAMPLES_MAX) {
            shared.examples[shared.count++] = *rec;
            shared.generation++;
        }
        LightLock_Unlock(&shared.lock);
        LightEvent_Signal(&shared.wake);
    } else {
        LightLock_Lock(&shared.lock);
        ui->show = SHOW_LEARNING;
        if (shared.trained) {
            ui->gesture = gesture_classify(&infer, rec, &ui->p);
            ui->distance = gesture_strangeness(shared.examples, shared.count, rec, ui->gesture);
            ui->show = ui->distance > GESTURE_MAX_STRANGENESS ? SHOW_UNKNOWN : SHOW_GESTURE;
        }
        LightLock_Unlock(&shared.lock);
    }
}

static void loop(C3D_RenderTarget *top, C3D_RenderTarget *bottom)
{
    static gesture_example rec;
    ui_state ui = { .show = SHOW_HINT, .steps = ROUND_STEPS };
    u32 recording = 0;
    int frame = 0;
    float slowest = 0.0f;
    u64 begin = svcGetSystemTick(), last = begin;

    while (aptMainLoop()) {
        hidScanInput();
        u32 down = hidKeysDown(), held = hidKeysHeld(), up = hidKeysUp();
        if (down & KEY_START)
            break;
        if (!recording && (down & (KEY_LEFT | KEY_RIGHT))) {
            int step = down & KEY_RIGHT ? 1 : GESTURE_CLASSES - 1;
            ui.teaching = (ui.teaching + step) % GESTURE_CLASSES;
            ui.show = SHOW_HINT;
        }
        if (!recording && (down & (KEY_A | KEY_B))) {
            recording = down & KEY_A ? KEY_A : KEY_B;
            ui.show = recording == KEY_A ? SHOW_TEACHING : SHOW_TESTING;
            ui.trace = &rec;
            rec.frames = 0;
        }
        if (recording && (held & recording))
            read_gyro(&rec);
        if (recording && (up & recording)) {
            finish(&rec, recording, &ui);
            recording = 0;
        }

        LightLock_Lock(&shared.lock);
        for (int c = 0; c < GESTURE_CLASSES; c++)
            ui.counts[c] = 0;
        for (int i = 0; i < shared.count; i++)
            ui.counts[shared.examples[i].label]++;
        ui.ready = gesture_ready(shared.examples, shared.count);
        ui.step = shared.step;
        ui.loss = shared.loss;
        LightLock_Unlock(&shared.lock);
        ui.seconds = (svcGetSystemTick() - begin) / (CPU_TICKS_PER_MSEC * 1000.0f);

        C3D_FrameBegin(C3D_FRAME_SYNCDRAW);
        C2D_SceneBegin(top);
        ui_draw_top(&ui);
        C2D_SceneBegin(bottom);
        ui_draw_bottom(&ui);
        C3D_FrameEnd(0);

        u64 now = svcGetSystemTick();
        float ms = (now - last) / CPU_TICKS_PER_MSEC;
        last = now;
        if (ms > slowest)
            slowest = ms;
        if (++frame % 60 == 0) {
            ui.slowest_ms = slowest;
            slowest = 0.0f;
        }
    }
}

int main(void)
{
    gfxInitDefault();
    HIDUSER_EnableGyroscope();

    const char *err = start();
    if (err) {
        consoleInit(GFX_TOP, NULL);
        printf("%s\n\nPress START to quit.\n", err);
        while (aptMainLoop()) {
            hidScanInput();
            if (hidKeysDown() & KEY_START)
                break;
            gspWaitForVBlank();
        }
    } else {
        C3D_Init(C3D_DEFAULT_CMDBUF_SIZE);
        C2D_Init(4096);
        C2D_Prepare();
        ui_init();
        loop(C2D_CreateScreenTarget(GFX_TOP, GFX_LEFT),
             C2D_CreateScreenTarget(GFX_BOTTOM, GFX_LEFT));
        ui_exit();
        C2D_Fini();
        C3D_Fini();
    }

    if (worker) {
        shared.quit = 1;
        LightEvent_Signal(&shared.wake);
        threadJoin(worker, U64_MAX);
        threadFree(worker);
    }
    mlp_free(train.g);
    mlp_free(infer.g);
    HIDUSER_DisableGyroscope();
    gfxExit();
    return 0;
}
