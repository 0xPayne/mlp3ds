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

static void test_leaves(void)
{
    mlp_graph *g = mlp_new(1);
    int x = mlp_input(g, 4, 3);
    int w = mlp_param(g, 3, 2);

    CHECK(x == 0 && w == 1);
    CHECK(mlp_rows(g, x) == 4 && mlp_cols(g, x) == 3);
    CHECK(mlp_rows(g, w) == 3 && mlp_cols(g, w) == 2);
    CHECK(mlp_grad(g, x) == NULL);
    CHECK(mlp_grad(g, w) != NULL);
    CHECK(mlp_data(g, w)[5] == 0.0f);
    CHECK(mlp_error(g) == NULL);
    mlp_free(g);
}

static void test_errors_stick(void)
{
    mlp_graph *g = mlp_new(1);
    CHECK(mlp_input(g, 0, 3) == -1);
    CHECK(mlp_error(g) != NULL);
    CHECK(mlp_param(g, 2, 2) == -1);
    CHECK(mlp_data(g, 0) == NULL);
    mlp_free(g);
}

int main(void)
{
    test_leaves();
    test_errors_stick();

    if (failures) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    puts("all tests passed");
    return 0;
}
