#!/bin/sh
set -eu
build=${1:-../cpu}
g++ -std=c++17 -O0 -ffunction-sections -fdata-sections -Isrc -Iinclude -Iggml/include q4lab/cost_test.cpp -Wl,--gc-sections -L"$build/bin" -lggml-base -Wl,-rpath,"$(realpath "$build/bin")" -o "$build/q4-cost"
