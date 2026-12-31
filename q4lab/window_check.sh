#!/bin/sh
set -eu
tmp=$(mktemp -d)
trap 'rm -f "$tmp/check"; rmdir "$tmp"' EXIT
g++ -std=c++17 -Wno-subobject-linkage -Iinclude -Iggml/include -Iggml/src -ffunction-sections -fdata-sections \
    q4lab/window_test.cpp -Wl,--gc-sections -pthread -o "$tmp/check"
"$tmp/check"
