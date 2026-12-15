/*
 * Times mlp3ds on the console for the README: a read and a training step
 * for three network sizes, and the memory each graph holds.
 * tools/check_3ds_template.sh builds it inside the devkitPro template.
 *
 * Each time is the median of 7 rounds, with the fastest and slowest round.
 * A round repeats the call until it lasts at least 20 ms.
 */
#include <3ds.h>
#include <stdio.h>
#include <stdlib.h>

#include "mlp3ds.h"

#define BATCH  16
#define ROUNDS 7

typedef struct {
    const char *name;
    int in, hidden, out;
} net;

static const net nets[] = {
    { "XOR",     2,   8,   2 },
    { "gesture", 60,  32,  3 },
    { "digits",  784, 128, 10 },
};

typedef struct {
    mlp_graph *g;
    int top;   /* probs to read, or loss to train on */
} job;

static float uniform(void)
{
    return rand() / (float)RAND_MAX * 2 - 1;
}

/* A graph like the README's: in, relu hidden, softmax out. Labels too when
 * it trains. */
static job build(const net *n, int rows, int train)
{
    mlp_graph *g = mlp_new(1);
    int x = mlp_input(g, rows, n->in);
    int logits = mlp_dense(g, mlp_relu(g, mlp_dense(g, x, n->hidden)), n->out);
    int top = mlp_softmax(g, logits);
    if (train) {
        int y = mlp_input(g, rows, n->out);
        top = mlp_softmax_xent(g, logits, y);
        for (int i = 0; i < rows; i++)
            mlp_data(g, y)[i * n->out + rand() % n->out] = 1;
    }
    for (int i = 0; i < rows * n->in && !mlp_error(g); i++)
        mlp_data(g, x)[i] = uniform();
    return (job){ g, top };
}

static void read_once(job *j)
{
    mlp_forward(j->g, j->top);
}

static void step_once(job *j)
{
    mlp_forward(j->g, j->top);
    mlp_backward(j->g, j->top);
    mlp_adam(j->g, 0.001f);
}

static double round_ms(void (*run)(job *), job *j, int reps)
{
    u64 start = svcGetSystemTick();
    for (int i = 0; i < reps; i++)
        run(j);
    return (svcGetSystemTick() - start) / CPU_TICKS_PER_MSEC;
}

static int by_value(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Milliseconds per call: the median round, and the fastest and slowest. */
static double time_ms(void (*run)(job *), job *j, double *lo, double *hi)
{
    int reps = 1;
    while (round_ms(run, j, reps) < 20)   /* also warms up */
        reps *= 2;
    double t[ROUNDS];
    for (int r = 0; r < ROUNDS; r++)
        t[r] = round_ms(run, j, reps) / reps;
    qsort(t, ROUNDS, sizeof *t, by_value);
    *lo = t[0];
    *hi = t[ROUNDS - 1];
    return t[ROUNDS / 2];
}

static void show(void)
{
    gfxFlushBuffers();
    gspWaitForVBlank();
}

static void bench(const net *n)
{
    job read = build(n, 1, 0), train = build(n, BATCH, 1);
    if (mlp_error(read.g) || mlp_error(train.g)) {
        printf("%s: build failed\n", n->name);
        mlp_free(read.g);
        mlp_free(train.g);
        return;
    }

    double lo, hi, ms;
    printf("%s %d-%d-%d\n", n->name, n->in, n->hidden, n->out);
    ms = time_ms(read_once, &read, &lo, &hi);
    printf("  read      %8.4f ms (%.4f-%.4f)\n", ms, lo, hi);
    show();

    mlp_forward(train.g, train.top);
    float first = mlp_data(train.g, train.top)[0];
    ms = time_ms(step_once, &train, &lo, &hi);
    mlp_forward(train.g, train.top);
    printf("  step x%d  %8.4f ms (%.4f-%.4f)\n", BATCH, ms, lo, hi);
    printf("  loss %.3f -> %.3f, memory %.1f KB read, %.1f KB train\n\n",
           first, mlp_data(train.g, train.top)[0],
           mlp_bytes(read.g) / 1024.0, mlp_bytes(train.g) / 1024.0);
    show();
    mlp_free(read.g);
    mlp_free(train.g);
}

int main(void)
{
    gfxInitDefault();
    consoleInit(GFX_TOP, NULL);

    bool is_new = false;
    APT_CheckNew3DS(&is_new);
    printf("mlp3ds %s on a %s 3DS, one core\n\n", MLP3DS_VERSION, is_new ? "New" : "Old");
    show();
    for (size_t i = 0; i < sizeof nets / sizeof *nets; i++)
        bench(&nets[i]);
    printf("Press START to quit.\n");

    while (aptMainLoop()) {
        hidScanInput();
        if (hidKeysDown() & KEY_START)
            break;
        gspWaitForVBlank();
    }
    gfxExit();
    return 0;
}
