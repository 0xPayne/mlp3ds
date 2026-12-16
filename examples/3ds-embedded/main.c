/*
 * Runs a network whose weights are built into the program. data/xor.bin is
 * the file examples/xor.c saves after it trains on XOR on a PC. The devkitPro
 * template turns each data/NAME.bin into NAME_bin and NAME_bin_size, declared
 * in NAME_bin.h, so the weights need no romfs and no file access.
 */
#include <3ds.h>
#include <stdio.h>
#include <string.h>

#include "mlp3ds.h"
#include "xor_bin.h"

static void run_xor(void)
{
    /* The same graph examples/xor.c trained, without the training nodes. */
    mlp_graph *g = mlp_new(1);
    int x = mlp_input(g, 4, 2);
    int probs = mlp_softmax(g, mlp_dense(g, mlp_relu(g, mlp_dense(g, x, 8)), 2));
    if (mlp_error(g) || mlp_load_mem(g, xor_bin, xor_bin_size) != 0) {
        printf("could not load the weights\n");
        mlp_free(g);
        return;
    }

    const float in[] = { 0, 0,  0, 1,  1, 0,  1, 1 };
    memcpy(mlp_data(g, x), in, sizeof in);
    mlp_forward(g, probs);
    printf("mlp3ds %s, weights built into the program:\n\n", MLP3DS_VERSION);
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

    run_xor();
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
