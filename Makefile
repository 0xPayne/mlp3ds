CC      ?= cc
CFLAGS  ?= -O2
FLAGS   := -std=c99 -Wall -Wextra -Wpedantic -Iinclude $(CFLAGS)
SAN     := -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer

LIB     := $(wildcard src/*.c)
HDR     := include/mlp3ds.h src/internal.h

.PHONY: all test clean

DIGITS  := tools/digits.c tools/digits.h

all: build/test build/test_digits build/train_mnist

build/test: tests/test.c $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) tests/test.c $(LIB) -o $@ -lm

build/test_digits: tests/test_digits.c $(DIGITS) $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) -Itools tests/test_digits.c tools/digits.c $(LIB) -o $@ -lm

build/%: tools/%.c $(DIGITS) $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $< tools/digits.c $(LIB) -o $@ -lm

test: build/test build/test_digits
	./build/test
	./build/test_digits

clean:
	rm -rf build
