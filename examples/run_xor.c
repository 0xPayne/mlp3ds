#include <stdio.h>
#include <string.h>
#include "mlp3ds.h"

int main(void)
{
    /* The network examples/xor.c trained, built for one sample. */
    mlp_graph *g = mlp_new(1);
    int x = mlp_input(g, 1, 2);
    int probs = mlp_softmax(g, mlp_dense(g, mlp_relu(g, mlp_dense(g, x, 8)), 2));
    if (mlp_error(g) || mlp_load(g, "xor.mlp3") != 0) {
        printf("could not load xor.mlp3\n");
        mlp_free(g);
        return 1;
    }

    const float samples[4][2] = { { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 } };
    for (int i = 0; i < 4; i++) {
        memcpy(mlp_data(g, x), samples[i], sizeof samples[i]);
        mlp_forward(g, probs);
        const float *p = mlp_data(g, probs);
        printf("%g xor %g = %d  (probabilities %.3f %.3f)\n", samples[i][0], samples[i][1],
               mlp_argmax(g, probs, 0), p[0], p[1]);
    }
    mlp_free(g);
    return 0;
}
