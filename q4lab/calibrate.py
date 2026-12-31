"""Convert one clean upstream moe-cache-tune run directory to an advisory fit."""
import argparse
import json
import math
from pathlib import Path
from sweep import read, upstream


def calibrate(folder):
    runs = []
    shape = None
    for path in sorted(folder.glob('run-*.json')):
        r = json.loads(path.read_text())
        if any(not math.isfinite(r[k]) or r[k]<0 for k in ('up_mib','cpu','tokens','ms','mib','share')):
            raise ValueError('invalid parameter')
        if not r['tokens'] or not r['ms'] or path.stem!=f"run-{r['mib']}-{r['share']:g}":
            raise ValueError('inconsistent run metadata')
        layers, used, groups, _ = read(path.with_suffix('.trace'))
        layout = (layers,used,[(g.layers,g.n_expert,g.nb2) for g in groups])
        if shape is not None and shape!=layout:
            raise ValueError('inconsistent layer groups')
        shape = layout
        gib = sum(g.expert_bytes*len(g.layers) for g in groups)/sum(len(g.layers) for g in groups)/2**30
        r['up_gib'] = r['up_mib']/1024/r['tokens']
        r['cpu_gib'] = r['cpu']*gib/r['tokens']
        runs.append(r)
    sizes = {r['mib'] for r in runs}
    if len(sizes)!=2 or {(r['mib'],r['share']) for r in runs} != {
            (size,share) for size in sizes for share in upstream['CALIB_SHARES']}:
        raise ValueError('expected exactly two sizes x three upstream shares')
    model, errors, ok = upstream['fit'](runs)
    if not ok:
        raise ValueError('unphysical fit')
    return dict(model,relative_fit_errors=errors,layout=shape)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    model = calibrate(a.folder)
    with a.output.open('x') as f:
        json.dump(model,f,indent=2,allow_nan=False)
