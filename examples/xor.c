#include <stdio.h>
#include <string.h>
#include "mlp3ds.h"

int main(void)
{
    mlp_graph *g = mlp_new(42);                      /* seed for weight init */
    int x = mlp_input(g, 4, 2);                      /* 4 samples, 2 floats each */
    int y = mlp_input(g, 4, 2);                      /* one-hot labels */
    int hidden = mlp_relu(g, mlp_dense(g, x, 8));
    int logits = mlp_dense(g, hidden, 2);
    int probs = mlp_softmax(g, logits);
    int loss = mlp_softmax_xent(g, logits, y);
    if (mlp_error(g)) {
        printf("%s\n", mlp_error(g));
        mlp_free(g);
        return 1;
    }

    const float in[]  = { 0, 0,  0, 1,  1, 0,  1, 1 };
    const float out[] = { 1, 0,  0, 1,  0, 1,  1, 0 };   /* XOR, one-hot */
    memcpy(mlp_data(g, x), in, sizeof in);
    memcpy(mlp_data(g, y), out, sizeof out);

    for (int step = 0; step < 500; step++) {
        mlp_forward(g, loss);
        mlp_backward(g, loss);
        mlp_adam(g, 0.05f);
    }

    mlp_forward(g, probs);
    for (int i = 0; i < 4; i++) {
        int answer = mlp_argmax(g, probs, i);
        printf("%g xor %g = %d  (probability %.3f)\n", in[2 * i], in[2 * i + 1],
               answer, mlp_data(g, probs)[2 * i + answer]);
    }
    mlp_save(g, "xor.mlp3");
    mlp_free(g);
}
