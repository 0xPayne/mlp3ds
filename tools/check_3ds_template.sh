#!/bin/sh
# Follow the README's "Adding it to a 3DS project" steps on a fresh copy of
# the devkitPro 3DS template, then build examples/3ds/main.c with it.
# Needs devkitARM. Leaves build/mlp3ds-xor.3dsx.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)/mlp3ds-xor
mkdir -p "$work"

curl -fsSL https://codeload.github.com/devkitPro/3ds-examples/tar.gz/refs/heads/master \
    | tar -xz -C "$work" --strip-components=3 '3ds-examples-master/templates/application'

cd "$work"
cp "$root/examples/3ds/main.c" source/main.c
mkdir -p include source/mlp3ds
cp "$root/include/mlp3ds.h" include/
cp "$root"/src/* source/mlp3ds/
sed -i 's|^SOURCES\([[:space:]]*\):=.*|SOURCES\1:=\tsource source/mlp3ds|' Makefile
grep -q 'source/mlp3ds' Makefile

make
mkdir -p "$root/build"
cp mlp3ds-xor.3dsx "$root/build/"
