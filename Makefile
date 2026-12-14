CC      ?= cc
CFLAGS  ?= -O2
CFLAGS  += -std=c99 -Wall -Wextra -Wpedantic -Iinclude
SAN     := -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer

LIB     := $(wildcard src/*.c)
HDR     := include/mlp3ds.h src/internal.h

.PHONY: all test clean

all: build/test

build/test: tests/test.c $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) $(SAN) tests/test.c $(LIB) -o $@ -lm

build/%: tools/%.c $(LIB) $(HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) $< $(LIB) -o $@ -lm

test: build/test
	./build/test

clean:
	rm -rf build
