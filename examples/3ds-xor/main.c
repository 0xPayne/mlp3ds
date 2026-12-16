/*
 * The smallest 3DS program that trains with mlp3ds: it trains a network on
 * XOR on the console and prints its answers. tools/check_3ds_template.sh
 * builds it inside the devkitPro template, set up the way the README
 * describes.
 */
#include <3ds.h>
#include <stdio.h>
#include <string.h>

#include "mlp3ds.h"

static void train_xor(void)
{
    mlp_graph *g = mlp_new(42);
    int x = mlp_input(g, 4, 2);
    int y = mlp_input(g, 4, 2);
    int logits = mlp_dense(g, mlp_tanh(g, mlp_dense(g, x, 8)), 2);
    int probs = mlp_softmax(g, logits);
    int loss = mlp_softmax_xent(g, logits, y);
    if (mlp_error(g)) {
        printf("build failed: %s\n", mlp_error(g));
        mlp_free(g);
        return;
    }

    const float in[]  = { 0, 0,  0, 1,  1, 0,  1, 1 };
    const float out[] = { 1, 0,  0, 1,  0, 1,  1, 0 };
    memcpy(mlp_data(g, x), in, sizeof in);
    memcpy(mlp_data(g, y), out, sizeof out);

    u64 start = svcGetSystemTick();
    for (int step = 0; step < 500; step++) {
        mlp_forward(g, loss);
        mlp_backward(g, loss);
        mlp_adam(g, 0.05f);
    }
    double ms = (svcGetSystemTick() - start) / CPU_TICKS_PER_MSEC;

    mlp_forward(g, probs);
    printf("mlp3ds %s trained XOR in %.0f ms:\n\n", MLP3DS_VERSION, ms);
    for (int i = 0; i < 4; i++) {
        int answer = mlp_argmax(g, probs, i);
        printf("%g xor %g = %d  (probability %.3f)\n", in[2 * i], in[2 * i + 1],
               answer, mlp_data(g, probs)[2 * i + answer]);
    }
    mlp_free(g);
}

int main(void)
{
    gfxInitDefault();
    consoleInit(GFX_TOP, NULL);

    train_xor();
    printf("\nPress START to quit.\n");

    while (aptMainLoop()) {
        hidScanInput();
        if (hidKeysDown() & KEY_START)
            break;
        gspWaitForVBlank();
    }
    gfxExit();
    return 0;
}
