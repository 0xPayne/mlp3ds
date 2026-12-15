#!/bin/sh
# Follow the README's "Adding it to a 3DS project" steps on a fresh copy of
# the devkitPro 3DS template, then build an example with it: its main.c, and
# its data/ folder if it has one, and any extra CFLAGS. Needs devkitARM.
# Leaves build/NAME.3dsx.
#
#   tools/check_3ds_template.sh examples/3ds mlp3ds-xor
#   tools/check_3ds_template.sh examples/3ds-embedded mlp3ds-xor-embedded -DMLP3DS_NO_TRAINING
set -eu
example=$(cd "$1" && pwd)
name=$2
cflags=${3:-}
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
if [ -n "$cflags" ]; then
    awk -v f="$cflags" '{ print } /^CFLAGS[ \t]*\+=[ \t]*\$\(INCLUDE\) -D__3DS__$/ { print "CFLAGS\t+=\t" f }' \
        Makefile > Makefile.new
    mv Makefile.new Makefile
    grep -q -- "$cflags" Makefile
fi

make
mkdir -p "$root/build"
cp "$name.3dsx" "$root/build/"
