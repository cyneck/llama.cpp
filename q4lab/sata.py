"""Index GGUF, train a next-layer hint trie, pack a separate cold store and replay."""
from collections import Counter, defaultdict, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import re
import sys

from sweep import read


def routes(trace):
    layers,_,groups,records = read(trace)
    sizes = {g.n_expert for g in groups}
    if len(sizes)!=1 or max(sizes)>256:
        raise ValueError('requires uniform expert count <=256')
    rows = [(l,tuple(dict.fromkeys(ids))) for l,k,ids in records if len(ids)==k]
    if not rows:
        raise ValueError('no single-token lookups')
    return layers,sizes.pop(),rows


def train(rows, support=4):
    seen = Counter()
    edges = defaultdict(Counter)
    for (l,ids),(n,targets) in zip(rows,rows[1:]):
        if n==l+1:
            for e in ids:
                seen[l,e] += 1
                edges[l,e].update(targets)
    tree = {}
    for key,counter in edges.items():
        target = min(counter,key=lambda e:(-counter[e],e))
        confidence = 1000*counter[target]//seen[key]
        if seen[key]>=support and confidence>=750:
            tree[key] = target,confidence
    return tree


def predict(tree,l,ids):
    candidates = [tree[l,e] for e in ids if (l,e) in tree]
    if candidates:
        return l+1,max(candidates,key=lambda p:p[1])[0]


def save_plan(path,nl,ne,tree):
    with path.open('x') as f:
        print(1,nl,ne,len(tree),file=f)
        for (l,e),(target,c) in sorted(tree.items()):
            print(l,e,target,c,file=f)


def index(model):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gguf-py'))
    from gguf import GGUFReader
    reader = GGUFReader(str(model))
    entries = defaultdict(list)
    names = defaultdict(set)
    counts = set()
    for t in reader.tensors:
        match = re.fullmatch(r'blk\.(\d+)\.ffn_(gate_up|gate|up|down)_exps\.weight',t.name)
        if not match:
            continue
        l = int(match[1])
        if len(t.shape)!=3 or not 1<=int(t.shape[2])<=256 or match[2] in names[l]:
            raise ValueError(t.name)
        names[l].add(match[2])
        count = int(t.shape[2])
        counts.add(count)
        size,extra = divmod(int(t.n_bytes),count)
        if not size or extra or t.data_offset+int(t.n_bytes)>model.stat().st_size:
            raise ValueError('bad expert extent')
        for e in range(count):
            entries[l,e].append((int(t.data_offset)+e*size,size))
    if len(counts)!=1 or any(v not in ({'gate','up','down'},{'gate_up','down'}) for v in names.values()):
        raise ValueError('requires complete, uniform expert tensors in one GGUF')
    return dict(entries)


def order(keys,rows):
    # Greedy co-access clustering within a layer. Original expert IDs are preserved.
    freq = Counter()
    near = defaultdict(Counter)
    for l,ids in rows:
        for e in ids:
            freq[l,e] += 1
            near[l,e].update((l,j) for j in ids if j!=e)
    groups = defaultdict(set)
    for key in keys:
        groups[key[0]].add(key)
    for l in sorted(groups):
        left = groups[l]
        prev = None
        while left:
            best = min(left,key=lambda k:(-near[prev][k],-freq[k],k))
            yield best
            left.remove(best)
            prev = best


def fetch(file,ranges):
    blocks = []
    for off,size in ranges:
        file.seek(off)
        data = file.read(size)
        if len(data)!=size:
            raise EOFError('short expert read')
        blocks.append(data)
    return b''.join(blocks)


def pack(model,entries,rows,dest):
    import shutil
    if shutil.disk_usage(dest.parent).free < sum(n for rs in entries.values() for _,n in rs)+4096*len(entries):
        raise ValueError('insufficient free space for separate copy')
    packed = {}
    with model.open('rb') as src,dest.open('xb') as out:
        for key in order(entries,rows):
            data = fetch(src,entries[key])
            out.write(bytes(-out.tell()%4096))
            packed[key] = [(out.tell(),len(data))]
            out.write(data)
    with model.open('rb') as src,dest.open('rb') as out:
        for key,rs in packed.items():
            if fetch(src,entries[key])!=fetch(out,rs):
                raise ValueError('copy mismatch')
    with Path(str(dest)+'.map').open('x') as f:
        print(1,model.stat().st_size,sum(map(len,entries.values())),file=f)
        for key,ranges in entries.items():
            off = packed[key][0][0]
            for src,size in ranges:
                print(src,off,size,file=f)
                off += size
    return packed


class Tier:
    def __init__(self,limit):
        if limit<0:
            raise ValueError('negative capacity')
        self.limit,self.used,self.data = limit,0,OrderedDict()

    def get(self,key):
        if key in self.data:
            self.data.move_to_end(key)
            return self.data[key]

    def put(self,key,data):
        if len(data)>self.limit:
            return
        if key in self.data:
            self.used -= len(self.data.pop(key))
        while self.used+len(data)>self.limit:
            self.used -= len(self.data.popitem(last=False)[1])
        self.used += len(data)
        self.data[key] = data


def grouped_reads(disk,entries,keys,stats):
    # Only merge adjacent spans already demanded by this lookup. Never fill a gap.
    chunks = {}
    ranges = sorted((off,size,k) for k in keys if len(entries[k])==1 for off,size in entries[k])
    i = 0
    while i<len(ranges):
        start,size,key = ranges[i]
        j = i+1
        while j<len(ranges) and ranges[j][0]==start+size and size+ranges[j][1]<=2**20:
            size += ranges[j][1]
            j += 1
        if j>i+1:
            data = fetch(disk,[(start,size)])
            stats['reads'] += 1
            stats['bytes'] += size
            for off,n,key in ranges[i:j]:
                chunks[key] = data[off-start:off-start+n]
        i = j
    return chunks


def replay(source,entries,rows,tree,gpu,ram):
    l1,l2 = Tier(gpu),Tier(ram)
    stats = Counter(requests=0,device=0,host=0,reads=0,bytes=0,prefetch=0,useful=0,wasted_bytes=0)
    digest = hashlib.sha256()
    last = -1
    budget = 0
    pending = None
    with source.open('rb',buffering=0) as disk,source.open('rb',buffering=0) as hint,ThreadPoolExecutor(1) as pool:
        for l,ids in rows:
            if l<=last:
                budget = 0
            last = l
            cold = [(l,e) for e in ids if (l,e) not in l1.data and (l,e) not in l2.data
                    and (not pending or pending[0]!=(l,e))]
            chunks = grouped_reads(disk,entries,cold,stats)
            for e in ids:
                key = l,e
                stats['requests'] += 1
                data = l1.get(key)
                if data is not None:
                    stats['device'] += 1
                else:
                    data = l2.get(key)
                    if data is not None:
                        stats['host'] += 1
                    else:
                        if pending and pending[0]==key:
                            data = pending[1].result()
                            stats['useful'] += 1
                            pending = None
                        elif key in chunks:
                            data = chunks.pop(key)
                        else:
                            data = fetch(disk,entries[key])
                            stats['bytes'] += len(data)
                            stats['reads'] += len(entries[key])
                        l2.put(key,data)
                    stats['upload_bytes'] += len(data)
                    l1.put(key,data)
                digest.update(data)
            if pending:
                stats['wasted_bytes'] += len(pending[1].result())
                pending = None
            key = predict(tree,l,ids)
            if key in entries and key not in l1.data and key not in l2.data:
                size = sum(n for _,n in entries[key])
                if size<=2**20 and budget+size<=4*2**20:
                    budget += size
                    stats['bytes'] += size
                    stats['reads'] += len(entries[key])
                    stats['prefetch'] += 1
                    pending = key,pool.submit(fetch,hint,entries[key])
        if pending:
            stats['wasted_bytes'] += len(pending[1].result())
    return dict(stats,sha256=digest.hexdigest(),device_used=l1.used,host_used=l2.used)


def save_index(path,source,entries):
    data = dict(source=source.name,size=source.stat().st_size,page=4096,
                ranges={f'{l}/{e}':rs for (l,e),rs in entries.items()})
    with path.open('x') as f:
        json.dump(data,f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('trace',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--model',type=Path)
    p.add_argument('--pack',action='store_true')
    p.add_argument('--gpu-mib',type=int,default=20480)
    p.add_argument('--ram-mib',type=int,default=32768)
    p.add_argument('--replay',action='store_true')
    a = p.parse_args()
    if (a.pack or a.replay) and not a.model:
        p.error('model required')
    nl,ne,rows = routes(a.trace)
    first = min(l for l,_ in rows)
    starts = [i for i,(l,_) in enumerate(rows) if l==first]
    if len(starts)<2:
        p.error('need at least two passes')
    split = starts[len(starts)*3//4]
    training,test = rows[:split],rows[split:]
    tree = train(training)
    a.out.mkdir(parents=True)
    if tree:
        save_plan(a.out/'plan.txt',nl,ne,tree)
    predicted = correct = 0
    for (l,ids),(n,actual) in zip(test,test[1:]):
        key = predict(tree,l,ids)
        if key:
            predicted += 1
            correct += key[0]==n and key[1] in actual
    report = dict(train=len(training),test=len(test),rules=len(tree),predicted=predicted,correct=correct)
    if a.model:
        entries = index(a.model)
        if any((l,e) not in entries for l,ids in rows for e in ids) or max(e for l,e in entries)+1!=ne:
            p.error('trace/model layout mismatch')
        save_index(a.out/'index.json',a.model,entries)
        variants = [('gguf',a.model,entries)]
        if a.pack:
            dest = a.out/'cluster.bin'
            packed = pack(a.model,entries,training,dest)
            save_index(a.out/'cluster.json',dest,packed)
            variants.append(('cluster',dest,packed))
        if a.replay:
            for label,src,idx in variants:
                for mode,t in [('base',{}),('hint',tree)]:
                    row = replay(src,idx,test,t,a.gpu_mib<<20,a.ram_mib<<20)
                    if 'gguf_base' in report and row['sha256']!=report['gguf_base']['sha256']:
                        raise ValueError('replay payload mismatch')
                    report[label+'_'+mode] = row
    (a.out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=='__main__':
    main()
