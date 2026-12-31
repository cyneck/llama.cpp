"""Replay trusted, bounded MCT1 traces with upstream group and CPU-share accounting."""
import argparse
import json
import math
from pathlib import Path
import runpy
import struct

upstream = runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/moe-cache-tune.py'))


def read(path):
    if not 16 <= Path(path).stat().st_size <= 64*1024**2:
        raise ValueError('expected 16 bytes to 64 MiB')
    try:
        trace = upstream['read_trace'](path)
    except (SystemExit, struct.error, OverflowError) as exc:
        raise ValueError('bad MCT1 structure') from exc
    layers, used, groups, records = trace
    if not (1 <= layers <= 512 and 1 <= used <= 64 and groups and records):
        raise ValueError('invalid shape or empty trace')
    owner = {}
    for g in groups:
        if not (used <= g.n_expert <= 4096 and g.layers and g.nb2 and min(g.nb2)>0
                and 0 < g.host_bytes <= g.dev_host_bytes and g.alignment>0
                and not g.alignment & (g.alignment-1)
                and math.isfinite(g.split_sum) and 0 < g.split <= g.split_sum):
            raise ValueError('invalid group')
        for il in g.layers:
            if il in owner or il>=layers:
                raise ValueError('duplicate or invalid layer')
            owner[il] = g
    for il,k,ids in records:
        if (il not in owner or k!=used or not ids or len(ids)%k or len(ids)>32*k
                or min(ids)<0 or max(ids)>=owner[il].n_expert):
            raise ValueError('unsupported record or invalid expert')
    return trace


def sweep(trace, capacities, shares):
    _, used, groups, records = trace
    for mib in capacities:
        for share in shares:
            if not (0 <= mib <= 1048576 and 0 <= share <= 1):
                raise ValueError('invalid budget or share')
            slots = [upstream['n_slots_of'](g,mib,used if share else 0,used) for g in groups]
            up, cpu = upstream['replay'](trace,mib,share,0)
            yield dict(mib=mib,share=share,slots=slots,records=len(records),
                       uploaded_B_per_token=up*2**30,cpu_B_per_token=cpu*2**30)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('trace')
    p.add_argument('--mib',nargs='+',type=int,default=[0,2048,4096,8192])
    p.add_argument('--share',nargs='+',type=float,default=[0,.5,1])
    a = p.parse_args()
    try:
        for row in sweep(read(a.trace),a.mib,a.share):
            print(json.dumps(row))
    except (ValueError,OSError) as exc:
        p.error(str(exc))
