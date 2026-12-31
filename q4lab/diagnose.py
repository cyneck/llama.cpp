"""Cross-platform host-only A/B diagnostic. A successful run is not a performance gate."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
from bench import run, sha


def summarize(data):
    rows = data['rounds'][1:]
    paths = data['paths']
    total = lambda key: sum(row[key] for row in paths)
    return dict(ttft_ms=statistics.median(x['ttft_ms'] for row in rows for x in row['rows']),
                tpot_p95_ms=data['tpot_p95_ms'],
                throughput=statistics.median(row['total_tps'] for row in rows),
                hit_rate=total('hits')/(total('hits')+total('misses')),
                uploaded_bytes=total('bytes'),cpu_experts=total('cpu'),
                peak_mib=data['peak_mib'],policy=data.get('cost_counts'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('server')
    p.add_argument('model')
    p.add_argument('out',type=Path)
    p.add_argument('--ns',type=int,nargs=3,required=True,metavar=('UPLOAD','CPU','DISPATCH'))
    p.add_argument('--mib',type=int,default=4096)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--full',action='store_true')
    p.add_argument('--reverse',action='store_true')
    a = p.parse_args()
    if min(a.ns[:2])<=0 or a.ns[2]<0 or max(a.ns)>10**9 or a.mib<=0 or a.rounds<1:
        p.error('invalid cost, capacity or rounds')
    root = a.out
    root.mkdir(parents=True)
    hashes = dict(server=sha(a.server),model=sha(a.model))
    for name,cmd in [('gpu',['nvidia-smi','-q']),('version',[a.server,'--version'])]:
        try:
            with (root/(name+'.txt')).open('wb') as f:
                subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=20,check=True)
        except (OSError,subprocess.SubprocessError) as e:
            print(name,e,file=sys.stderr)
    a.host = a.observe = True
    a.pinned = a.trace = a.require_graph = False
    a.share = .5
    summary = {}
    any_change = False
    for ctx in ([4096,32768,131072] if a.full else [4096]):
        for n in (1,2):
            tag = f'{ctx}-{n}'
            entry = summary[tag] = {}
            a.compare = None
            for arm in (['cost','base'] if a.reverse else ['base','cost']):
                a.out = root/arm
                a.cost_ns = ','.join(map(str,a.ns)) if arm=='cost' else None
                if not run(a,hashes,ctx,n):
                    print('failed, inspect',a.out/tag/'result.json',file=sys.stderr)
                    return 1
                data = json.loads((a.out/tag/'result.json').read_text())
                entry[arm] = summarize(data)
                if arm=='cost':
                    any_change |= entry[arm]['policy']['changed']>0
                a.compare = a.out
            entry['tokens_match'] = True
            entry['active'] = entry['cost']['policy']['changed']>0
            (root/'summary.json').write_text(json.dumps(summary,indent=2))
    if not any_change:
        print('No decision changed. Inconclusive.',file=sys.stderr)
        return 2
    print('A/B complete. Check active flags and hardware counters before interpretation.')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
