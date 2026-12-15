/*
 * Teach the console gestures by moving it, then let it recognize them.
 *
 * A training thread runs at a lower priority than the main loop, so it uses
 * the time the main loop spends waiting for the screen and never delays a
 * frame. It trains its own graph and hands the weights to the main loop's
 * graph through mlp_save_mem and mlp_load_mem.
 */
#include <3ds.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gesture.h"

#define EXAMPLES_MAX 60
#define ROUND_STEPS  300   /* Adam steps after each new example */
#define BATCH        16

/* Shared between the main loop and the training thread. The lock guards
 * the examples and the weights. */
static struct {
    LightLock       lock;
    LightEvent      wake;
    gesture_example examples[EXAMPLES_MAX];
    int             count;
    volatile int    generation;   /* bumped by each new example */
    volatile int    quit;
    unsigned char  *weights;
    size_t          weights_size;
    int             fresh;        /* weights the main loop has not loaded */
    volatile int    step;         /* progress of the current round */
    volatile float  loss;
} shared;

/* The training thread's own copy, so it holds the lock only to copy. */
static gesture_example local[EXAMPLES_MAX];

static void publish(gesture_net *net, int step, float loss)
{
    LightLock_Lock(&shared.lock);
    mlp_save_mem(net->g, shared.weights, shared.weights_size);
    shared.fresh = 1;
    shared.step = step;
    shared.loss = loss;
    LightLock_Unlock(&shared.lock);
}

static void train_thread(void *arg)
{
    gesture_net *net = arg;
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
            loss = gesture_train_step(net, local, count, &rng);
            if (step % 25 == 0)
                publish(net, step, loss);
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

/* Runs until START. Returns NULL, or what went wrong. */
static const char *run(gesture_net *train, gesture_net *infer)
{
    if (gesture_net_build(train, BATCH, 1) || gesture_net_build(infer, 1, 1))
        return "could not build the networks";
    LightLock_Init(&shared.lock);
    LightEvent_Init(&shared.wake, RESET_ONESHOT);
    shared.weights_size = mlp_save_size(train->g);
    shared.weights = malloc(shared.weights_size);
    if (!shared.weights)
        return "out of memory";

    s32 prio = 0x30;
    svcGetThreadPriority(&prio, CUR_THREAD_HANDLE);
    Thread worker = threadCreate(train_thread, train, 64 * 1024, prio + 1, -2, false);
    if (!worker)
        return "could not start the training thread";

    float coefficient;
    if (R_SUCCEEDED(HIDUSER_GetGyroscopeRawToDpsCoefficient(&coefficient)) && coefficient > 0.0f)
        raw_per_dps = coefficient;

    static gesture_example rec;
    char result[64] = "";
    int teaching = 0, recording = 0, trained = 0, frame = 0;
    float slowest = 0.0f, slowest_shown = 0.0f;
    u64 last = svcGetSystemTick();

    while (aptMainLoop()) {
        hidScanInput();
        u32 down = hidKeysDown(), held = hidKeysHeld(), up = hidKeysUp();
        if (down & KEY_START)
            break;
        if (!recording && (down & KEY_RIGHT))
            teaching = (teaching + 1) % GESTURE_CLASSES;
        if (!recording && (down & KEY_LEFT))
            teaching = (teaching + GESTURE_CLASSES - 1) % GESTURE_CLASSES;

        if (!recording && (down & (KEY_A | KEY_B))) {
            recording = down & KEY_A ? KEY_A : KEY_B;
            rec.frames = 0;
        }
        if (recording && (held & recording))
            read_gyro(&rec);
        if (recording && (up & recording)) {
            float peak = gesture_peak(&rec), p;
            if (rec.frames < GESTURE_FRAMES_MIN) {
                snprintf(result, sizeof result, "Too short: hold the button longer.");
            } else if (peak < GESTURE_MIN_TURN) {
                snprintf(result, sizeof result, "Too little turning (%.0f deg/s).", peak);
            } else if (recording == KEY_A) {
                snprintf(result, sizeof result, "Taught gesture %d (%.0f deg/s).", teaching + 1, peak);
                rec.label = teaching;
                LightLock_Lock(&shared.lock);
                if (shared.count < EXAMPLES_MAX) {
                    shared.examples[shared.count++] = rec;
                    shared.generation++;
                }
                LightLock_Unlock(&shared.lock);
                LightEvent_Signal(&shared.wake);
            } else if (!trained) {
                snprintf(result, sizeof result, "Still learning: try again in a moment.");
            } else {
                int guess = gesture_classify(infer, &rec, &p);
                LightLock_Lock(&shared.lock);
                float d = gesture_strangeness(shared.examples, shared.count, &rec, guess);
                LightLock_Unlock(&shared.lock);
                if (d > GESTURE_MAX_STRANGENESS)
                    snprintf(result, sizeof result, "Not one I know (distance %.1f from %d).",
                             d, guess + 1);
                else
                    snprintf(result, sizeof result, "Gesture %d (distance %.1f, p %.2f, %.0f deg/s).",
                             guess + 1, d, p, peak);
            }
            recording = 0;
        }

        LightLock_Lock(&shared.lock);
        if (shared.fresh) {
            mlp_load_mem(infer->g, shared.weights, shared.weights_size);
            shared.fresh = 0;
            trained = 1;
        }
        int counts[GESTURE_CLASSES] = { 0 };
        for (int i = 0; i < shared.count; i++)
            counts[shared.examples[i].label]++;
        int ready = gesture_ready(shared.examples, shared.count);
        LightLock_Unlock(&shared.lock);

        printf("\x1b[1;1Hmlp3ds %s gesture example\n\n", MLP3DS_VERSION);
        printf("Teach: LEFT/RIGHT picks a gesture.\n");
        printf("  Hold A, tilt or turn the console, let go.\n");
        printf("Test: hold B, tilt or turn it, let go.\n");
        printf("The gyroscope sees turning, not moving.\n");
        printf("Distance 1 is like your examples, over %.0f is new.\n\n",
               GESTURE_MAX_STRANGENESS);
        for (int c = 0; c < GESTURE_CLASSES; c++)
            printf("  %c gesture %d: %2d examples\x1b[K\n",
                   c == teaching ? '>' : ' ', c + 1, counts[c]);
        printf("\n");
        if (!ready)
            printf("Teach each gesture at least twice.\x1b[K\n");
        else
            printf("Training: step %3d of %d, loss %.3f\x1b[K\n",
                   shared.step, ROUND_STEPS, shared.loss);
        if (recording)
            printf("Recording: %3d frames\x1b[K\n", rec.frames);
        else
            printf("%s\x1b[K\n", result);
        printf("\nSlowest frame in the last second: %.1f ms\x1b[K\n", slowest_shown);
        printf("\nSTART quits.\n");

        gspWaitForVBlank();
        u64 now = svcGetSystemTick();
        float ms = (now - last) / CPU_TICKS_PER_MSEC;
        last = now;
        if (ms > slowest)
            slowest = ms;
        if (++frame % 60 == 0) {
            slowest_shown = slowest;
            slowest = 0.0f;
        }
    }

    shared.quit = 1;
    LightEvent_Signal(&shared.wake);
    threadJoin(worker, U64_MAX);
    threadFree(worker);
    return NULL;
}

int main(void)
{
    gfxInitDefault();
    consoleInit(GFX_TOP, NULL);
    HIDUSER_EnableGyroscope();

    static gesture_net train, infer;
    const char *err = run(&train, &infer);
    if (err) {
        printf("%s\n\nPress START to quit.\n", err);
        while (aptMainLoop()) {
            hidScanInput();
            if (hidKeysDown() & KEY_START)
                break;
            gspWaitForVBlank();
        }
    }

    mlp_free(train.g);
    mlp_free(infer.g);
    free(shared.weights);
    HIDUSER_DisableGyroscope();
    gfxExit();
    return 0;
}
