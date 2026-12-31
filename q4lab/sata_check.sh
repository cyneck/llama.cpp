#!/bin/sh
set -eu
build=${1:-../cpu}
out=$2
mkdir "$out"
python3 q4lab/sata_fixture.py "$out/in"
python3 q4lab/sata.py "$out/in/fixture.trace" "$out/out" --model "$out/in/layout.gguf" --pack --replay --gpu-mib 1 --ram-mib 2
for t in sata store; do
    g++ -std=c++17 -pthread -Iinclude -Iggml/include "q4lab/${t}_test.cpp" -L"$build/bin" -lllama -Wl,-rpath,"$(realpath "$build/bin")" -o "$build/$t-test"
done
"$build/sata-test" "$out/out/plan.txt" "$out/out/cluster.bin"
"$build/store-test" "$out/in/layout.gguf" "$out/out/cluster.bin"
