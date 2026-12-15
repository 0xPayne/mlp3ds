// C++ programs link against the C library through the header's extern "C".
#include <cstdio>

#include "mlp3ds.h"

int main()
{
    mlp_graph *g = mlp_new(1);
    int x = mlp_input(g, 1, 2);
    int y = mlp_sigmoid(g, x);
    mlp_data(g, x)[0] = 0.0f;
    mlp_forward(g, y);
    bool ok = !mlp_error(g) && mlp_data(g, y)[0] == 0.5f;
    mlp_free(g);
    std::puts(ok ? "C++ links and runs" : "C++ check failed");
    return ok ? 0 : 1;
}
