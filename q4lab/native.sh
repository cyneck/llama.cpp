#!/bin/sh
set -eu
build=${1:-../cpu}
g++ -std=c++17 -O1 -ffunction-sections -fdata-sections -Isrc -Iinclude -Iggml/include q4lab/native.cpp -Wl,--gc-sections -L"$build/bin" -lggml-base -Wl,-rpath,"$(realpath "$build/bin")" -o "$build/q4-native"
python3 q4lab/parity.py "$build/q4-native"
