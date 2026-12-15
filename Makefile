CC      ?= cc
CXX     ?= c++
CFLAGS  ?= -O2
FLAGS   := -std=c99 -Wall -Wextra -Wpedantic -Iinclude $(CFLAGS)
SAN     := -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer

LIB     := $(wildcard src/*.c)
HDR     := include/mlp3ds.h src/mlp_internal.h

.PHONY: all test test-export size-3ds clean

DIGITS  := tools/digits.c tools/digits.h

all: build/test build/test_infer build/test_digits build/train_mnist build/xor build/test_cxx

build/test: tests/test.c $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) tests/test.c $(LIB) -o $@ -lm

build/test_infer: tests/test_infer.c $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) -DMLP3DS_NO_TRAINING tests/test_infer.c $(LIB) -o $@ -lm

build/test_digits: tests/test_digits.c $(DIGITS) $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) -Itools tests/test_digits.c tools/digits.c $(LIB) -o $@ -lm

build/xor: examples/xor.c $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) examples/xor.c $(LIB) -o $@ -lm

# The library compiled as C, linked into a C++ program.
build/test_cxx: tests/test_cxx.cpp $(LIB) $(HDR)
	@mkdir -p build/c
	cd build/c && $(CC) $(FLAGS:-Iinclude=-I../../include) -c $(addprefix ../../,$(LIB))
	$(CXX) -Wall -Wextra -Iinclude tests/test_cxx.cpp build/c/*.o -o $@ -lm

build/test_export: tests/test_export.c $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) -DMLP3DS_NO_TRAINING tests/test_export.c $(LIB) -o $@ -lm

build/%: tools/%.c $(DIGITS) $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $< tools/digits.c $(LIB) -o $@ -lm

# The README's example must be examples/xor.c, and it must learn XOR:
# p is above 0.5 exactly when the two inputs differ.
# Functions an inference build must leave out.
TRAINING_CODE := mlp_backward mlp_sgd mlp_adam mlp_grad matmul_backward \
	add_bias_backward activation_backward softmax_backward \
	softmax_xent_backward relu_df leaky_relu_df sigmoid_df tanh_df

test: all
	./build/test
	./build/test_infer
	! nm build/test_infer | grep -wE '_?($(subst $(eval) ,|,$(strip $(TRAINING_CODE))))'
	./build/test_cxx
	./build/test_digits
	awk '/^## Example/{f=1} f && /^```c$$/{c=1; next} c && /^```$$/{exit} c' README.md \
		| diff - examples/xor.c
	cd build && ./xor | tee xor.out
	awk '{ if (($$1 != $$3) != ($$NF > 0.5)) bad = 1 } END { exit bad }' build/xor.out

# Needs Python with numpy, torch and keras.
PYTHON  ?= python3

test-export: build/test_export
	$(PYTHON) tests/test_export.py

# The library's code size on the 3DS, with and without training. Needs devkitARM.
ARM     := $(DEVKITARM)/bin/arm-none-eabi
ARMFLAGS := -std=c99 -O2 -march=armv6k -mtune=mpcore -mfloat-abi=hard -mtp=soft -I../../include

size-3ds:
	@mkdir -p build/arm-train build/arm-infer
	cd build/arm-train && $(ARM)-gcc $(ARMFLAGS) -c $(addprefix ../../,$(LIB))
	cd build/arm-infer && $(ARM)-gcc $(ARMFLAGS) -DMLP3DS_NO_TRAINING -c $(addprefix ../../,$(LIB))
	$(ARM)-size -t build/arm-train/*.o
	$(ARM)-size -t build/arm-infer/*.o

clean:
	rm -rf build
