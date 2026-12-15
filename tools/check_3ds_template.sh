#!/bin/sh
# Follow the README's "Add it to your 3DS project" steps on a fresh copy of
# the devkitPro 3DS template, then build an example with it: its .c and .h files, and
# its data/ folder if it has one, and any extra CFLAGS. Needs devkitARM.
# Leaves build/NAME.3dsx.
#
# The library goes in as source, or with --lib NAME it links libNAME.a from
# the portlibs folder, where make install-3ds puts it.
#
#   tools/check_3ds_template.sh examples/3ds-xor mlp3ds-xor
#   tools/check_3ds_template.sh examples/3ds-embedded mlp3ds-xor-embedded -DMLP3DS_NO_TRAINING
#   tools/check_3ds_template.sh --lib mlp3ds examples/3ds-xor mlp3ds-xor-lib
set -eu
lib=
if [ "$1" = --lib ]; then
    lib=$2
    shift 2
fi
example=$(cd "$1" && pwd)
name=$2
cflags=${3:-}
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)/$name
mkdir -p "$work"

curl -fsSL https://codeload.github.com/devkitPro/3ds-examples/tar.gz/refs/heads/master \
    | tar -xz -C "$work" --strip-components=3 '3ds-examples-master/templates/application'

cd "$work"
cp "$example"/*.c source/
for h in "$example"/*.h; do
    if [ -e "$h" ]; then cp "$h" source/; fi
done
if [ -d "$example/data" ]; then
    mkdir -p data
    cp "$example"/data/* data/
fi
if [ -n "$lib" ]; then
    sed -i.bak -e 's|^LIBDIRS\([[:space:]]*\):=.*|LIBDIRS\1:= $(PORTLIBS) $(CTRULIB)|' \
        -e "s|^LIBS\\([[:space:]]*\\):=.*|LIBS\\1:= -l$lib -lctru -lm|" Makefile
    rm -f Makefile.bak
    grep -q "PORTLIBS) \$(CTRULIB)" Makefile
    grep -q -- "-l$lib -lctru" Makefile
else
    mkdir -p include source/mlp3ds
    cp "$root/include/mlp3ds.h" include/
    cp "$root"/src/* source/mlp3ds/
    sed -i.bak 's|^SOURCES\([[:space:]]*\):=.*|SOURCES\1:=\tsource source/mlp3ds|' Makefile
    rm -f Makefile.bak
    grep -q 'source/mlp3ds' Makefile
fi
if [ -n "$cflags" ]; then
    awk -v f="$cflags" '{ print } /^CFLAGS[ \t]*\+=[ \t]*\$\(INCLUDE\) -D__3DS__$/ { print "CFLAGS\t+=\t" f }' \
        Makefile > Makefile.new
    mv Makefile.new Makefile
    grep -q -- "$cflags" Makefile
fi

make
mkdir -p "$root/build"
cp "$name.3dsx" "$root/build/"
