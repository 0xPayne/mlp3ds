#!/bin/sh
# Follow the README's "Adding it to a 3DS project" steps on a fresh copy of
# the devkitPro 3DS template, then build an example with it: its main.c, and
# its data/ folder if it has one. Needs devkitARM. Leaves build/NAME.3dsx.
#
#   tools/check_3ds_template.sh examples/3ds mlp3ds-xor
set -eu
example=$(cd "$1" && pwd)
name=$2
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)/$name
mkdir -p "$work"

curl -fsSL https://codeload.github.com/devkitPro/3ds-examples/tar.gz/refs/heads/master \
    | tar -xz -C "$work" --strip-components=3 '3ds-examples-master/templates/application'

cd "$work"
cp "$example/main.c" source/main.c
if [ -d "$example/data" ]; then
    mkdir -p data
    cp "$example"/data/* data/
fi
mkdir -p include source/mlp3ds
cp "$root/include/mlp3ds.h" include/
cp "$root"/src/* source/mlp3ds/
sed -i 's|^SOURCES\([[:space:]]*\):=.*|SOURCES\1:=\tsource source/mlp3ds|' Makefile
grep -q 'source/mlp3ds' Makefile

make
mkdir -p "$root/build"
cp "$name.3dsx" "$root/build/"
