CC      ?= cc
CFLAGS  ?= -O2
FLAGS   := -std=c99 -Wall -Wextra -Wpedantic -Iinclude $(CFLAGS)
SAN     := -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer

LIB     := $(wildcard src/*.c)
HDR     := include/mlp3ds.h src/internal.h

.PHONY: all test clean

all: build/test

build/test: tests/test.c $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $(SAN) tests/test.c $(LIB) -o $@ -lm

build/%: tools/%.c tools/digits.c tools/digits.h $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(FLAGS) $< tools/digits.c $(LIB) -o $@ -lm

test: build/test
	./build/test

clean:
	rm -rf build
