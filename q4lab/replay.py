"""Offline, single-device, equal-slot policy experiment."""
import argparse
from collections import Counter, OrderedDict
import json
from pathlib import Path
import runpy


def budget(total, fixed, kv, state, compute, guard, slot):
    if min(total,fixed,kv,state,compute,guard)<0 or slot<=0:
        raise ValueError('invalid bytes')
    remaining = total-fixed-kv-state-compute-guard
    if remaining<0:
        raise ValueError('base allocation exceeds capacity')
    return remaining//slot


def replay(records, slots, size, cost=False, cpu=10, upload=12, gpu=2):
    if slots<0 or min(cpu,upload,gpu)<0:
        raise ValueError('negative capacity or time')
    cache, freq = OrderedDict(), Counter()
    hits = misses = host = moved = us = 0
    for step,(layer,used,ids) in enumerate(records):
        if step and step%256==0:
            freq = Counter({k:v//2 for k,v in freq.items() if v>=2})
        for expert in dict.fromkeys(ids):
            key = layer,expert
            freq[key] += 1
            if key in cache:
                cache.move_to_end(key)
                hits += 1
                us += gpu
                continue
            misses += 1
            victim = None
            if slots and len(cache)==slots:
                victim = next(iter(cache))
                if cost:
                    victim = min(cache,key=lambda k:freq[k])
            if not slots or (cost and (freq[key]*(cpu-gpu)<=upload or
                                        (victim and freq[key]<freq[victim]))):
                host += 1
                us += cpu
                continue
            if victim:
                del cache[victim]
            cache[key] = True
            moved += size
            us += upload+gpu
    return dict(hits=hits,misses=misses,cpu=host,bytes=moved,serial_us=us)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('trace')
    p.add_argument('slots',type=int)
    for name in ('cpu','upload','gpu'):
        p.add_argument('--'+name,type=float,required=True)
    a = p.parse_args()
    read = runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/moe-cache-tune.py'))['read_trace']
    _,_,groups,records = read(a.trace)
    sizes = {g.expert_bytes for g in groups}
    if len(sizes)!=1:
        p.error('requires uniform expert payloads')
    for cost in (False,True):
        print('cost' if cost else 'LRU',json.dumps(replay(records,a.slots,next(iter(sizes)),
                                                        cost,a.cpu,a.upload,a.gpu)))
