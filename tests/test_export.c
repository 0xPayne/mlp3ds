/*
 * Loads the file tests/test_export.py exported and checks that this graph
 * gives the outputs the exported model gave on the same inputs.
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "mlp3ds.h"

#define BATCH 5

static int read_floats(const char *path, float *dst, size_t n)
{
    FILE *f = fopen(path, "rb");
    size_t got = f ? fread(dst, sizeof(float), n, f) : 0;
    if (f)
        fclose(f);
    return got == n ? 0 : -1;
}

int main(void)
{
    mlp_graph *g = mlp_new(1);
    int x = mlp_input(g, BATCH, 4);
    int h1 = mlp_relu(g, mlp_dense(g, x, 16));
    int h2 = mlp_tanh(g, mlp_dense(g, h1, 8));
    int out = mlp_softmax(g, mlp_dense(g, h2, 3));
    if (mlp_error(g)) {
        fprintf(stderr, "%s\n", mlp_error(g));
        return 1;
    }

    float want[BATCH * 3];
    if (mlp_load(g, "build/export.mlp3") != 0
        || read_floats("build/export_in.bin", mlp_data(g, x), BATCH * 4) != 0
        || read_floats("build/export_out.bin", want, BATCH * 3) != 0) {
        fprintf(stderr, "test_export: run tests/test_export.py first\n");
        return 1;
    }

    mlp_forward(g, out);
    float worst = 0;
    for (int i = 0; i < BATCH * 3; i++)
        worst = fmaxf(worst, fabsf(mlp_data(g, out)[i] - want[i]));
    mlp_free(g);
    printf("max difference from the exported model: %g\n", worst);
    return worst < 1e-5f ? 0 : 1;
}
