CC      ?= cc
CXX     ?= c++
CFLAGS  ?= -O2
FLAGS   := -std=c99 -Wall -Wextra -Wpedantic -Iinclude $(CFLAGS)
SAN     := -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer

LIB     := $(wildcard src/*.c)
HDR     := include/mlp3ds.h src/mlp_internal.h
DIGITS  := examples/3ds-digits/digits.c examples/3ds-digits/digits.h
GESTURE := examples/3ds-gesture/gesture.c examples/3ds-gesture/gesture.h
PADDLE  := examples/3ds-paddle/paddle.c examples/3ds-paddle/paddle.h

.PHONY: all test test-export lib-3ds install-3ds dist-3ds size-3ds release-3ds clean

all: build/test build/test_infer build/test_gesture build/test_paddle build/test_digits build/train_mnist build/xor build/run_xor build/rings build/test_cxx

build/test: tests/test.c $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) tests/test.c $(LIB) -o $@ -lm

build/test_infer: tests/test_infer.c $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) -DMLP3DS_NO_TRAINING tests/test_infer.c $(LIB) -o $@ -lm

build/test_gesture: tests/test_gesture.c $(GESTURE) $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) -Iexamples/3ds-gesture tests/test_gesture.c examples/3ds-gesture/gesture.c $(LIB) -o $@ -lm

build/test_paddle: tests/test_paddle.c $(PADDLE) $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) -Iexamples/3ds-paddle tests/test_paddle.c examples/3ds-paddle/paddle.c $(LIB) -o $@ -lm

build/test_digits: tests/test_digits.c $(DIGITS) $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) -Iexamples/3ds-digits tests/test_digits.c examples/3ds-digits/digits.c $(LIB) -o $@ -lm

build/xor: examples/xor.c $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) examples/xor.c $(LIB) -o $@ -lm

build/run_xor: examples/run_xor.c $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) examples/run_xor.c $(LIB) -o $@ -lm

build/rings: examples/rings.c $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) examples/rings.c $(LIB) -o $@ -lm

# The library compiled as C, linked into a C++ program.
build/test_cxx: tests/test_cxx.cpp $(LIB) $(HDR)
	@mkdir -p build/c
	cd build/c && $(CC) $(FLAGS:-Iinclude=-I../../include) -c $(addprefix ../../,$(LIB))
	$(CXX) -Wall -Wextra -Wpedantic $(CFLAGS) -Iinclude tests/test_cxx.cpp build/c/*.o -o $@ -lm

build/test_export: tests/test_export.c $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) -DMLP3DS_NO_TRAINING tests/test_export.c $(LIB) -o $@ -lm

build/train_mnist: examples/3ds-digits/train_mnist.c $(DIGITS) $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $< examples/3ds-digits/digits.c $(LIB) -o $@ -lm

# Functions an inference build must leave out.
TRAINING_CODE := mlp_backward mlp_sgd mlp_adam mlp_grad matmul_backward \
	add_bias_backward activation_backward softmax_backward \
	softmax_xent_backward mse_backward relu_df leaky_relu_df sigmoid_df tanh_df

# The README's example must be examples/xor.c, and it must learn XOR: the
# answer is 1 exactly when the two inputs differ. examples/run_xor.c loads the
# weights it saves and must give the same answers.
test: all
	./build/test
	./build/test_infer
	./build/test_gesture
	./build/test_paddle
	! nm build/test_infer | grep -wE '_?($(subst $(eval) ,|,$(strip $(TRAINING_CODE))))'
	./build/test_cxx
	./build/test_digits
	awk '/^## Example/{f=1} f && /^```c$$/{c=1; next} c && /^```$$/{exit} c' README.md \
		| diff - examples/xor.c
	cd build && ./xor | tee xor.out && ./run_xor | tee run_xor.out
	awk '{ if (($$1 != $$3) != $$5) bad = 1 } END { exit bad || NR != 8 }' build/xor.out build/run_xor.out
	cd build && ./rings | tee rings.out
	awk '/test samples right/ { ok = $$1 >= 240 } END { exit !ok }' build/rings.out

# Needs Python with numpy, torch and keras.
PYTHON  ?= python3

test-export: build/test_export
	$(PYTHON) tests/test_export.py

# The library for 3DS programs, laid out like a devkitPro portlib: lib-3ds
# builds it in build/3ds, install-3ds copies it into $(DEVKITPRO)/portlibs/3ds,
# dist-3ds packs it for a release and size-3ds prints its code size.
# Flags follow the devkitPro 3DS template. Needs devkitARM.
ARM      := $(DEVKITARM)/bin/arm-none-eabi
ARMFLAGS := -std=c99 -Wall -Wextra -g -O2 -mword-relocations -ffunction-sections \
	-march=armv6k -mtune=mpcore -mfloat-abi=hard -mtp=soft -I../../../include
PORTLIB  := build/3ds

lib-3ds:
	@mkdir -p build/arm/train build/arm/infer $(PORTLIB)/lib $(PORTLIB)/include
	cd build/arm/train && $(ARM)-gcc $(ARMFLAGS) -c $(addprefix ../../../,$(LIB))
	cd build/arm/infer && $(ARM)-gcc $(ARMFLAGS) -DMLP3DS_NO_TRAINING -c $(addprefix ../../../,$(LIB))
	rm -f $(PORTLIB)/lib/*.a
	$(ARM)-ar rcs $(PORTLIB)/lib/libmlp3ds.a build/arm/train/*.o
	$(ARM)-ar rcs $(PORTLIB)/lib/libmlp3ds-infer.a build/arm/infer/*.o
	cp include/mlp3ds.h $(PORTLIB)/include/

install-3ds: lib-3ds
	mkdir -p $(DESTDIR)$(DEVKITPRO)/portlibs/3ds
	cp -R $(PORTLIB)/include $(PORTLIB)/lib $(DESTDIR)$(DEVKITPRO)/portlibs/3ds/

dist-3ds: lib-3ds
	tar -czf build/mlp3ds-3ds.tar.gz -C $(PORTLIB) include lib

# The 3DS apps and the portlib, in build/release for CI and releases. The
# digit app needs tools/fetch_mnist.sh first.
release-3ds: dist-3ds
	$(MAKE) -C examples/3ds-digits
	$(MAKE) -C examples/3ds-gesture
	$(MAKE) -C examples/3ds-paddle
	mkdir -p build/release
	cp examples/3ds-digits/mlp3ds.3dsx examples/3ds-gesture/mlp3ds-gesture.3dsx \
		examples/3ds-paddle/mlp3ds-paddle.3dsx \
		build/mlp3ds-3ds.tar.gz build/release/

size-3ds: lib-3ds
	$(ARM)-size -t $(PORTLIB)/lib/libmlp3ds.a | tail -1
	$(ARM)-size -t $(PORTLIB)/lib/libmlp3ds-infer.a | tail -1

clean:
	rm -rf build
