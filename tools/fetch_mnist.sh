#!/bin/sh
# Download MNIST into data/, which the trainer, the tests and the 3DS build read.
set -eu
cd "$(dirname "$0")/.."
mkdir -p data
for f in train-images-idx3-ubyte train-labels-idx1-ubyte \
         t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
    [ -f "data/$f" ] && continue
    curl -fsSL "https://storage.googleapis.com/cvdf-datasets/mnist/$f.gz" | gunzip > "data/$f.tmp"
    mv "data/$f.tmp" "data/$f"
done
