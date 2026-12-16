#include <stdio.h>
#include <string.h>
#include <math.h>
#include "mlp3ds.h"

#define TRAIN   1024   /* samples to train on */
#define TEST    256    /* samples kept back to check the network */
#define BATCH   32     /* samples in each training step */
#define ANSWERS 3      /* inner circle, middle ring, outside */

static float points[TRAIN + TEST][2];
static int rings[TRAIN + TEST];

/* A random float from -1 to 1, the same on every computer. */
static float coord(void)
{
    static unsigned state = 1;
    state = state * 1103515245u + 12345u;
    return (state >> 8) / 8388608.0f - 1.0f;
}

/* Makes up the samples. Each one is a random point, labeled with its ring. */
static void make_data(void)
{
    for (int i = 0; i < TRAIN + TEST; i++) {
        float px = coord(), py = coord();
        float r = sqrtf(px * px + py * py);
        points[i][0] = px;
        points[i][1] = py;
        rings[i] = r < 0.4f ? 0 : r < 0.8f ? 1 : 2;
    }
}

int main(void)
{
    make_data();

    mlp_graph *g = mlp_new(1);
    int x = mlp_input(g, BATCH, 2);
    int y = mlp_input(g, BATCH, ANSWERS);
    int hidden = mlp_relu(g, mlp_dense(g, x, 16));
    int logits = mlp_dense(g, hidden, ANSWERS);
    int probs = mlp_softmax(g, logits);
    int loss = mlp_softmax_xent(g, logits, y);
    if (mlp_error(g)) {
        printf("%s\n", mlp_error(g));
        mlp_free(g);
        return 1;
    }

    for (int step = 0; step < 3000; step++) {
        /* Copy the next BATCH samples and their one-hot labels in. */
        float *in = mlp_data(g, x), *label = mlp_data(g, y);
        memset(label, 0, BATCH * ANSWERS * sizeof(float));
        for (int i = 0; i < BATCH; i++) {
            int s = (step * BATCH + i) % TRAIN;
            in[2 * i] = points[s][0];
            in[2 * i + 1] = points[s][1];
            label[ANSWERS * i + rings[s]] = 1;
        }
        mlp_forward(g, loss);
        mlp_backward(g, loss);
        mlp_adam(g, 0.01f);
        if (step % 500 == 0)
            printf("step %4d  loss %.3f\n", step, mlp_data(g, loss)[0]);
    }

    /* Run each test sample alone and count the right answers. */
    mlp_set_batch(g, 1);
    int correct = 0;
    for (int s = TRAIN; s < TRAIN + TEST; s++) {
        memcpy(mlp_data(g, x), points[s], sizeof points[s]);
        mlp_forward(g, probs);
        correct += mlp_argmax(g, probs, 0) == rings[s];
    }
    printf("%d of %d test samples right\n", correct, TEST);

    if (mlp_save(g, "rings.mlp3") != 0)
        printf("could not save rings.mlp3\n");
    mlp_free(g);
    return 0;
}
