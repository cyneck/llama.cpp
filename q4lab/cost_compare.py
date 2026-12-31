"""Differential replay for single-token MCT1 and fixed adversarial workloads."""
import argparse
import json
import os
import random
import subprocess
from sweep import read, upstream


def cases(path):
    layers,k,groups,records = read(path)
    if len(groups)!=1 or any(len(ids)!=k for _,_,ids in records):
        raise ValueError('need one group and one token per lookup')
    g = groups[0]
    for slots in (k, max(k,11), max(k,53)):
        if slots<=layers*g.n_expert:
            yield 'forward',layers,g.n_expert,slots,k,g.expert_bytes,[(l,ids) for l,_,ids in records]
    rng = random.Random(42)
    for name,seq in (
        ('hot',[(0,[0,1])]*128),
        ('duplicate',[(0,[i%7]*2) for i in range(256)]),
        ('scan',[(i%2,[(i//2)%16,(i//2+1)%16]) for i in range(512)]),
        ('shift',[(0,[i%2+(i//64%2)*8,2+i%6]) for i in range(512)]),
        ('random',[(i%2,rng.sample(range(16),2)) for i in range(2048)])):
        yield name,2,16,4,2,294912,seq
    yield 'top8',2,256,32,8,294912,[(i%2,rng.sample(range(256),8)) for i in range(512)]


def run(binary,case,prices,enabled):
    name,layers,experts,slots,k,size,seq = case
    payload = f'{layers} {experts} {slots} {k}\n'+''.join(
        str(il)+' '+' '.join(map(str,ids))+'\n' for il,ids in seq)
    env = dict(os.environ,LLAMA_MOE_CACHE_IN_GRAPH='0',
               LLAMA_Q4_COST_NS=','.join(map(str,prices)) if enabled else '')
    result = subprocess.run([binary],input=payload,capture_output=True,text=True,check=True,env=env)
    observed = [tuple(map(int,row.split())) for row in result.stdout.splitlines()]
    evaluated,changed = map(int,result.stderr.split())
    cache = upstream['ClassLRU'](range(layers),experts,slots)
    carry = [0]*layers
    up,cpu,launch = prices

    def score(m,n):
        return max((m-n)*up,launch+cpu*n if n else 0)

    expected = []
    for il,ids in seq:
        def choose(m):
            cap,carry[il] = divmod(carry[il]+(m if cache.n_filled==slots else 0),2)
            if not enabled:
                return cap
            return min([cap]+list(range(cap)),key=lambda n:score(m,n))
        fills,host = cache.plan(il,ids,k,k,choose)
        expected.append((len(set(ids))-fills-host,fills,host))
    if expected!=observed:
        raise AssertionError((name,slots,enabled,'native planner differs from reference'))
    h,f,c = map(sum,zip(*observed))
    return dict(hits=h,hit_rate=h/(h+f+c),uploaded_bytes=f*size,cpu_experts=c,
                planned_ns=sum(score(m+n,n) for _,m,n in observed),evaluated=evaluated,changed=changed)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('binary')
    p.add_argument('trace')
    p.add_argument('--ns',type=int,nargs=3,default=[10000,15000,1000])
    a = p.parse_args()
    if min(a.ns[:2])<1 or a.ns[2]<0 or max(a.ns)>10**9:
        p.error('invalid prices')
    for case in cases(a.trace):
        print(json.dumps(dict(case=case[0],slots=case[3],records=len(case[-1]),ns=a.ns,
                              baseline=run(a.binary,case,a.ns,False),cost=run(a.binary,case,a.ns,True))))
