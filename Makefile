CC      ?= cc
CFLAGS  ?= -O2
FLAGS   := -std=c99 -Wall -Wextra -Wpedantic -Iinclude $(CFLAGS)
SAN     := -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer

LIB     := $(wildcard src/*.c)
HDR     := include/mlp3ds.h src/internal.h

.PHONY: all test clean

DIGITS  := tools/digits.c tools/digits.h

all: build/test build/test_digits build/train_mnist build/xor

build/test: tests/test.c $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) tests/test.c $(LIB) -o $@ -lm

build/test_digits: tests/test_digits.c $(DIGITS) $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) -Itools tests/test_digits.c tools/digits.c $(LIB) -o $@ -lm

build/xor: examples/xor.c $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) examples/xor.c $(LIB) -o $@ -lm

build/%: tools/%.c $(DIGITS) $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $< tools/digits.c $(LIB) -o $@ -lm

# The README's example must be examples/xor.c, and it must learn XOR:
# p is above 0.5 exactly when the two inputs differ.
test: build/test build/test_digits build/xor
	./build/test
	./build/test_digits
	awk '/^## Example/{f=1} f && /^```c$$/{c=1; next} c && /^```$$/{exit} c' README.md \
		| diff - examples/xor.c
	cd build && ./xor | tee xor.out
	awk '{ if (($$1 != $$3) != ($$NF > 0.5)) bad = 1 } END { exit bad }' build/xor.out

clean:
	rm -rf build
