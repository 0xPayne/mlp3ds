# Contributing

`make test` must pass before a pull request. [Build and test](README.md#build-and-test) lists what it needs.

## Add an op

Each op is a row in the `mlp__ops` table at the bottom of `src/mlp_ops.c`. Wrap each backward function in `TRAINING_ONLY(...)`, so a build with `-DMLP3DS_NO_TRAINING` leaves it out.

### An activation

An activation applies one function to each number. Adding one takes five steps:

1. Add `OP_YOURS` to the `mlp_op` enum in `src/mlp_internal.h`.
2. In `src/mlp_ops.c`, write the function and its derivative, with the derivative written in terms of the output `y`. Add both to the `activations` table. Sigmoid looks like this:

   ```c
   static float sigmoid(float x)       { return 1.0f / (1.0f + expf(-x)); }
   static float sigmoid_df(float y)    { return y * (1.0f - y); }
   ```

   ```c
       [OP_SIGMOID]    = { sigmoid, TRAINING_ONLY(sigmoid_df) },
   ```

3. Add a builder next to the others. Then add a row in `mlp__ops` that points at the shared kernels:

   ```c
   int mlp_sigmoid(mlp_graph *g, int x)    { return activation(g, OP_SIGMOID, x); }
   ```

   ```c
       [OP_SIGMOID]      = { 1, activation_forward, TRAINING_ONLY(activation_backward) },
   ```

4. Declare the builder in `include/mlp3ds.h`. Add it to the `activations` list in `tests/test.c`, and add its expected values to `test_activation_values`. The tests then check its gradient, and check that it learns XOR.
5. Add the derivative's name to `TRAINING_CODE` in the `Makefile`. `make test` then checks that a build with `-DMLP3DS_NO_TRAINING` leaves it out.

### Any other op

Any other op takes six steps in five files. `add_bias` is a short one to copy.

1. Add `OP_YOURS` to the `mlp_op` enum in `src/mlp_internal.h`.
2. In `src/mlp_ops.c`, write the builder. It checks the inputs' shapes and calls `mlp__push`:

   ```c
   int mlp_add_bias(mlp_graph *g, int x, int bias)
   {
       if (!check_inputs(g, x, bias))
           return -1;
       if (NODE(bias)->cap != 1 || NODE(bias)->cols != NODE(x)->cols)
           return mlp__fail(g, "add_bias: bias must be 1 x cols(x)");
       return mlp__push(g, OP_ADD_BIAS, x, bias, NODE(x)->cap, NODE(x)->cols);
   }
   ```

3. Write the forward and backward kernels. Forward fills `n->val` for `n->rows` rows. Backward adds into its inputs' gradients with `+=`, because a node can be the input of more than one other node. A node made by `mlp_input` has no gradient, so check for `NULL` before writing to it.

   ```c
   static void add_bias_backward(mlp_graph *g, mlp_node *y)
   {
       mlp_node *x = NODE(y->a), *b = NODE(y->b);
       for (int i = 0; i < y->rows; i++) {
           const float *dy = y->grad + i * y->cols;
           for (int j = 0; j < y->cols; j++) {
               if (x->grad)
                   x->grad[i * y->cols + j] += dy[j];
               if (b->grad)
                   b->grad[j] += dy[j];
           }
       }
   }
   ```

4. Add a row to `mlp__ops`, with the backward in `TRAINING_ONLY(...)`. When the output has one row per input row, set `rowwise` to 1. The output's row count then follows `mlp_set_batch`.
5. Declare the builder in `include/mlp3ds.h`. Add a gradient check to `tests/test.c` like `test_grad_add_bias`. The check compares your backward against finite differences.
6. Add the backward's name to `TRAINING_CODE` in the `Makefile`.

New optimizers go in `src/mlp_optim.c` and loop over the `OP_PARAM` nodes.
