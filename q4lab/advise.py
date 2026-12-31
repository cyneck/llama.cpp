"""Advisory only. Act at the next independent context creation, never on live state."""
import argparse
import json
import math
from pathlib import Path
from sweep import read, sweep, upstream


def limits(samples, quantum=256, windows=3):
    current = pending = count = 0
    if quantum<=0 or windows<=0:
        raise ValueError('invalid hysteresis')
    for row in samples:
        total, *parts = [row[k] for k in ('total','fixed','kv','state','compute','guard')]
        if any(type(x)!=int or x<0 for x in [total,*parts]):
            raise ValueError('nonnegative integer MiB required')
        free = total-sum(parts)
        if free<0:
            raise ValueError('base allocation exceeds capacity')
        target = free//quantum*quantum
        if target<=current:
            current, count = target, 0
        else:
            pending = min(pending,target) if count else target
            count += 1
            if count>=windows:
                current, count = pending, 0
        yield current


def rank(trace, cap, model):
    keys = ('base','up','cpu','split','overlap')
    if not all(type(model[k]) in (int,float) and math.isfinite(model[k]) for k in keys):
        raise ValueError('invalid fit')
    if (model['base']<=0 or min(model['up'], model['cpu'])<=0 or model['split']<0
            or -model['overlap']>min(model['up'], model['cpu'])):
        raise ValueError('unphysical model')
    layout = [trace[0],trace[1],[[g.layers,g.n_expert,g.nb2] for g in trace[2]]]
    if 'layout' in model and model['layout']!=layout:
        raise ValueError('trace shape differs from calibration')
    rows = []
    for row in sweep(trace, sorted({0,cap//2,cap}), [0,.25,.5,.75,1]):
        if not all(row['slots']) and row['share']:
            continue
        score = upstream['model_ms'](model,row['uploaded_B_per_token']/2**30,
                                    row['cpu_B_per_token']/2**30,row['share'])
        if score>0 and math.isfinite(score):
            rows.append(dict(row, predicted_ms=score))
    if not rows:
        raise ValueError('no valid estimate')
    return sorted(rows,key=lambda row: row['predicted_ms'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('trace')
    p.add_argument('samples',type=Path)
    p.add_argument('fit',type=Path)
    a = p.parse_args()
    caps = list(limits(json.loads(a.samples.read_text())))
    if not caps:
        p.error('empty sample list')
    print(json.dumps(dict(limits_mib=caps,candidates=rank(read(a.trace),caps[-1],
                                                         json.loads(a.fit.read_text()))),indent=2))
