/* Train the digit classifier on MNIST and save its weights. */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "digits.h"

#define BATCH 32

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s DATA_DIR OUT.mlp3 [epochs] [seed]\n", argv[0]);
        return 2;
    }
    int epochs = argc > 3 ? atoi(argv[3]) : 5;
    uint32_t seed = argc > 4 ? (uint32_t)strtoul(argv[4], NULL, 10) : 1;

    char images[512], labels[512];
    digits_set train, test;
    snprintf(images, sizeof images, "%s/train-images-idx3-ubyte", argv[1]);
    snprintf(labels, sizeof labels, "%s/train-labels-idx1-ubyte", argv[1]);
    if (digits_load(&train, images, labels, 60000)) {
        fprintf(stderr, "cannot read %s\n", images);
        return 1;
    }
    snprintf(images, sizeof images, "%s/t10k-images-idx3-ubyte", argv[1]);
    snprintf(labels, sizeof labels, "%s/t10k-labels-idx1-ubyte", argv[1]);
    if (digits_load(&test, images, labels, 10000)) {
        fprintf(stderr, "cannot read %s\n", images);
        return 1;
    }

    mlp_graph *g = mlp_new(seed);
    digits_net net = digits_build(g, BATCH);
    int *order = malloc(train.count * sizeof *order);
    if (mlp_error(g) || !order) {
        fprintf(stderr, "build failed: %s\n", mlp_error(g) ? mlp_error(g) : "out of memory");
        return 1;
    }
    for (int i = 0; i < train.count; i++)
        order[i] = i;

    for (int epoch = 1; epoch <= epochs; epoch++) {
        clock_t start = clock();
        float loss = 0.0f;
        int steps = 0;
        digits_shuffle(order, train.count, &seed);
        for (int i = 0; i + BATCH <= train.count; i += BATCH, steps++)
            loss += digits_step(g, net, &train, order + i, BATCH, 1e-3f);
        double secs = (double)(clock() - start) / CLOCKS_PER_SEC;
        printf("epoch %d  loss %.4f  test %.2f%%  %.1fs\n", epoch, loss / steps,
               100.0f * digits_accuracy(g, net, &test), secs);
    }

    if (mlp_save(g, argv[2])) {
        fprintf(stderr, "cannot write %s\n", argv[2]);
        return 1;
    }
    free(order);
    digits_free(&train);
    digits_free(&test);
    mlp_free(g);
    return 0;
}
