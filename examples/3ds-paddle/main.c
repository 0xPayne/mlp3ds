/*
 * A paddle game against a CPU that learns where your shots will land.
 *
 * Each time you hit the ball, the CPU asks its network where the ball will
 * reach its side and moves there. When the ball arrives, the real height
 * becomes a new example, and the network trains for a few Adam steps each
 * frame. The network is tiny, so it trains in the main loop, with no thread.
 */
#include <3ds.h>
#include <citro2d.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "paddle.h"
#include "ui.h"

#define STEPS_PER_FRAME 4
#define PAUSE_FRAMES    60    /* after a point, before the next serve */
#define DEADZONE        15    /* circle pad units, so drift stays still */

static paddle_net net;

static void serve(paddle_ball *b)
{
    b->x = PADDLE_FIELD_W / 2;
    b->y = PADDLE_FIELD_H / 2;
    b->vx = -PADDLE_SPEED;    /* towards you, so every rally starts with your shot */
    b->vy = (rand() % 5 - 2) * 0.75f;
}

/* Adds a rally to the bottom screen's chart, dropping the oldest. */
static void chart(ui_state *ui, float miss, int caught)
{
    if (ui->history == UI_HISTORY) {
        for (int i = 1; i < UI_HISTORY; i++) {
            ui->misses[i - 1] = ui->misses[i];
            ui->caught[i - 1] = ui->caught[i];
        }
        ui->history--;
    }
    ui->misses[ui->history] = miss;
    ui->caught[ui->history++] = caught;
}

static float clamp_paddle(float y)
{
    const float lo = PADDLE_HEIGHT / 2, hi = PADDLE_FIELD_H - PADDLE_HEIGHT / 2;
    return y < lo ? lo : y > hi ? hi : y;
}

static float player_move(void)
{
    u32 held = hidKeysHeld();
    if (held & KEY_DUP)
        return -5;
    if (held & KEY_DDOWN)
        return 5;
    circlePosition pad;
    hidCircleRead(&pad);
    return abs(pad.dy) < DEADZONE ? 0 : -pad.dy / 25.0f;
}

static void loop(C3D_RenderTarget *top, C3D_RenderTarget *bottom)
{
    ui_state ui = { .show = SHOW_START, .player_y = PADDLE_FIELD_H / 2,
                    .cpu_y = PADDLE_FIELD_H / 2, .guess = -1, .steps = PADDLE_STEPS };
    paddle_ball launch = { 0 };  /* the ball as you sent it, for the next example */
    int pause = 0, steps_left = 0, frame = 0;
    float slowest = 0.0f;
    u64 last = svcGetSystemTick();
    serve(&ui.ball);

    while (aptMainLoop()) {
        hidScanInput();
        u32 down = hidKeysDown();
        if (down & KEY_START)
            break;
        if (down & KEY_Y) {
            paddle_net_free(&net);
            if (paddle_net_build(&net, svcGetSystemTick()) != 0)
                break;
            ui.history = ui.rallies = ui.step = steps_left = 0;
            ui.guess = -1;
            serve(&ui.ball);
            if (ui.show != SHOW_START) {
                ui.show = SHOW_FORGOT;
                pause = PAUSE_FRAMES;
            }
        }
        if (ui.show == SHOW_START && (down & KEY_A))
            ui.show = SHOW_PLAY;
        if (pause > 0 && --pause == 0)
            ui.show = SHOW_PLAY;

        ui.player_y = clamp_paddle(ui.player_y + player_move());

        if (ui.show == SHOW_PLAY) {
            paddle_ball *b = &ui.ball;
            paddle_event e = paddle_play(b, ui.player_y, ui.cpu_y);
            if (e == PADDLE_YOU_HIT) {
                launch = *b;
                ui.guess = paddle_predict(&net, b);
            } else if ((e == PADDLE_CPU_HIT || e == PADDLE_CPU_MISSED) && ui.guess >= 0) {
                /* Where the ball really arrived is the next example. */
                paddle_remember(&net, &launch, b->y);
                chart(&ui, fabsf(ui.guess - b->y), e == PADDLE_CPU_HIT);
                ui.rallies++;
                steps_left = PADDLE_STEPS;
                ui.guess = -1;
            } else if (e == PADDLE_POINT_YOU || e == PADDLE_POINT_CPU) {
                if (e == PADDLE_POINT_YOU)
                    ui.you++;
                else
                    ui.cpu++;
                ui.show = e == PADDLE_POINT_YOU ? SHOW_POINT_YOU : SHOW_POINT_CPU;
                pause = PAUSE_FRAMES;
                serve(b);
            }
        }

        /* The CPU goes where its network expects the ball, or to the middle. */
        float target = ui.guess >= 0 ? ui.guess : PADDLE_FIELD_H / 2;
        float d = fmaxf(-PADDLE_CPU_MOVE, fminf(PADDLE_CPU_MOVE, target - ui.cpu_y));
        ui.cpu_y = clamp_paddle(ui.cpu_y + d);

        for (int i = 0; i < STEPS_PER_FRAME && steps_left > 0; i++, steps_left--)
            ui.loss = paddle_train_step(&net);
        ui.step = PADDLE_STEPS - steps_left;

        C3D_FrameBegin(C3D_FRAME_SYNCDRAW);
        ui_draw_top(top, &ui);
        ui_draw_bottom(bottom, &ui);
        C3D_FrameEnd(0);

        u64 now = svcGetSystemTick();
        float ms = (now - last) / CPU_TICKS_PER_MSEC;
        last = now;
        if (ms > slowest)
            slowest = ms;
        if (++frame % 60 == 0) {
            ui.slowest_ms = slowest;
            slowest = 0.0f;
        }
    }
}

int main(void)
{
    gfxInitDefault();
    srand(svcGetSystemTick());

    if (paddle_net_build(&net, svcGetSystemTick()) != 0) {
        consoleInit(GFX_TOP, NULL);
        printf("Could not build the network.\n\nPress START to quit.\n");
        while (aptMainLoop()) {
            hidScanInput();
            if (hidKeysDown() & KEY_START)
                break;
            gspWaitForVBlank();
        }
    } else {
        C3D_Init(C3D_DEFAULT_CMDBUF_SIZE);
        C2D_Init(4096);
        C2D_Prepare();
        ui_init();
        loop(C2D_CreateScreenTarget(GFX_TOP, GFX_LEFT),
             C2D_CreateScreenTarget(GFX_BOTTOM, GFX_LEFT));
        ui_exit();
        C2D_Fini();
        C3D_Fini();
    }

    paddle_net_free(&net);
    gfxExit();
    return 0;
}
