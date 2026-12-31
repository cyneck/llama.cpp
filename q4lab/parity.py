"""Differential check against the actual CPU planner, without a model."""
import os
import random
import subprocess
import sys
from sweep import upstream

rng = random.Random(42)
cache = upstream['ClassLRU']([0, 1], 8, 4)
carry = [0, 0]
lines, expected = [], []
for i in range(4096):
    layer = i % 2
    ids = [rng.randrange(8), rng.randrange(8)]
    lines.append(f'{layer} {ids[0]} {ids[1]}\n')

    def choose(n):
        carry[layer] += n if cache.n_filled == 4 else 0
        count, carry[layer] = divmod(carry[layer], 2)
        return count

    fills, host = cache.plan(layer, ids, 2, 2, choose)
    expected.append(f'{len(set(ids))-fills-host} {fills} {host}')

for mode in ('0', '1', 'invalid'):
    result = subprocess.run([sys.argv[1]], text=True, check=True, capture_output=True,
                            env=dict(os.environ, LLAMA_Q4_STATS=mode), input=''.join(lines))
    assert result.stderr.strip() == 'observer rows '+('3' if mode == '1' else '0')
    assert result.stdout.splitlines() == expected
    print(mode, len(expected), 'planner rows matched')
