#!/bin/sh
set -eu
build=${1:-../cpu}
g++ -std=c++17 -O0 -ffunction-sections -fdata-sections -Icommon -Ivendor -Iinclude -Iggml/include q4lab/cpu_trace.cpp -Wl,--gc-sections -L"$build/bin" -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,"$(realpath "$build/bin")" -o "$build/q4-trace"
"$build/q4-trace" "$build/cpu.trace"
python3 q4lab/sweep.py "$build/cpu.trace" --mib 0 4 16 80 --share 0 0.5
