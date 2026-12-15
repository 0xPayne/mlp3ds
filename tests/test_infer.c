/*
 * Built with -DMLP3DS_NO_TRAINING. The Makefile also checks that no training
 * code is linked in.
 */
#include <stdio.h>
#include <string.h>

#include "mlp3ds.h"

static int failures;

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__,  \
                    #cond);                                            \
            failures++;                                                \
        }                                                              \
    } while (0)

/* Weights trained by the full library run the same here. */
static void test_runs_trained_weights(void)
{
    mlp_graph *g = mlp_new(1);
    int x = mlp_input(g, 4, 2);
    int probs = mlp_softmax(g, mlp_dense(g, mlp_relu(g, mlp_dense(g, x, 8)), 2));
    CHECK(mlp_load(g, "examples/3ds-embedded/data/xor.bin") == 0);
    const float in[] = { 0, 0,  0, 1,  1, 0,  1, 1 };
    memcpy(mlp_data(g, x), in, sizeof in);
    mlp_forward(g, probs);
    for (int i = 0; i < 4; i++)
        CHECK((mlp_data(g, probs)[2 * i + 1] > 0.5f) == (in[2 * i] != in[2 * i + 1]));
    mlp_free(g);
}

/* The digit demo's network, reading one drawing, holds only its values. */
static void test_bytes(void)
{
    mlp_graph *g = mlp_new(1);
    int probs = mlp_softmax(g, mlp_dense(g, mlp_relu(g, mlp_dense(g, mlp_input(g, 1, 784), 128)), 10));
    size_t values = 0;
    for (int i = 0; i <= probs; i++)
        values += (size_t)mlp_rows(g, i) * mlp_cols(g, i) * sizeof(float);
    size_t bytes = mlp_bytes(g);
    printf("784-128-10 for one sample, inference build: %zu bytes\n", bytes);
    CHECK(bytes >= values && bytes - values < 4096);
    mlp_free(g);
}

int main(void)
{
    test_runs_trained_weights();
    test_bytes();
    if (failures) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    printf("all inference tests passed\n");
    return 0;
}
