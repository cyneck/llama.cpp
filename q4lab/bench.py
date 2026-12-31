"""Local llama-server experiment. Python 3.10+, standard library."""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess as sp
import threading
import time
import urllib.request

http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
clock = time.perf_counter


if __package__:
    from .measure import Phases, digest, identity, sha
else:
    from measure import Phases, digest, identity, sha


def summarize(result):
    rows = [x for r in result['rounds'] if not r['warmup'] for x in r['rows']]
    means = [x['tpot_ms'] for x in rows if x['tpot_ms'] is not None]
    gaps = [g for x in rows for g in x['sse_gaps_ms']]
    def p95(values):
        return sorted(values)[math.ceil(.95*len(values))-1] if values else None
    result.update(p95_method='nearest rank', request_count=len(rows),
                  valid_tpot_count=len(means), client_sse_gap_count=len(gaps),
                  request_mean_tpot_p95_ms=p95(means), tpot_p95_ms=p95(means),
                  client_sse_gap_p95_ms=p95(gaps),
                  client_token_gap_p95_ms=p95(gaps) if all(x['events']==64 for x in rows) else None)


def post(url, body):
    return http.open(urllib.request.Request(url, json.dumps(body).encode(),
                     {'Content-Type': 'application/json'}), timeout=3600)


def stream(url, prompt, barrier):
    body = dict(prompt=prompt, n_predict=64, ignore_eos=True, stream=True,
                return_tokens=True, cache_prompt=False, seed=42, temperature=0)
    barrier.wait(timeout=20)
    start = clock()
    stamps, ids, end = [], [], {}
    with post(url+'/completion', body) as response:
        for line in response:
            if not line.startswith(b'data:') or line[5:].strip() == b'[DONE]':
                continue
            event = json.loads(line[5:])
            if event.get('error'):
                raise ValueError(event)
            tokens = event.get('tokens', [])
            if tokens:
                stamps.append(clock())
            ids.extend(tokens)
            if event.get('stop'):
                end = event
    if len(ids) != 64 or not end or end.get('truncated'):
        raise ValueError(('incomplete/truncated', len(ids), end))
    dt = stamps[-1]-stamps[0]
    return dict(ids=ids, ttft_ms=1000*(stamps[0]-start), events=len(stamps),
                sse_gaps_ms=[1000*(b-a) for a,b in zip(stamps,stamps[1:])],
                tpot_ms=1000*dt/63 if dt else None,
                decode_tps=63/dt if dt else None, timings=end.get('timings'), cached=end.get('tokens_cached'))


def observer(log):
    pattern = r'q4_stats_v1 path=(graph|host_small|host_large) hits=(\d+) misses=(\d+) cpu=(\d+) bytes=(\d+)'
    rows = [dict(path=path, hits=int(h), misses=int(m), cpu=int(c), bytes=int(b))
            for path,h,m,c,b in re.findall(pattern, log)]
    return rows or None


def check_paths(rows, host, require_graph):
    if not rows or [r['path'] for r in rows] != ['graph','host_small','host_large']:
        return 'expected exactly one complete observer report'
    if any(r['cpu']>r['misses'] for r in rows):
        return 'invalid CPU count'
    graph = rows[0]['hits']+rows[0]['misses']
    if host and graph:
        return 'unexpected graph lookups'
    if require_graph and not graph:
        return 'no graph lookup observed'
    if not sum(r['hits']+r['misses'] for r in rows):
        return 'no lookups observed'
    return None


def stats(log):
    pattern = r'ubatch\s*(<= 8|> 8): hits = (\d+), misses = (\d+) \((\d+) on the CPU\).*?uploaded = ([\d.]+) MiB'
    return [dict(batch=b, hits=int(h), misses=int(m), cpu=int(c),
                 approx_upload_bytes=round(float(u)*2**20))
            for b,h,m,c,u in re.findall(pattern, log)] or None


def monitor(stop, samples):
    fields = 'memory.used,pcie.rx_util,pcie.tx_util'
    while not stop.is_set():
        try:
            s = sp.check_output(['nvidia-smi','-i','0',
                '--query-gpu='+fields,
                '--format=csv,noheader,nounits'], timeout=5, stderr=sp.DEVNULL)
            values = (s.decode().strip().split(',')+['',''])[:3]
            samples.append([clock()]+[int(x) if x.strip().isdigit() else None for x in values])
        except sp.CalledProcessError:
            if fields == 'memory.used':
                return
            fields = 'memory.used'
            continue
        except (OSError, sp.SubprocessError):
            return
        stop.wait(.2)


def run(a, hashes, ctx, n):
    folder = a.out / f'{ctx}-{n}'
    folder.mkdir(parents=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    cmd = [a.server,'-m',a.model,'--port',str(port),'--host','127.0.0.1',
           '-np',str(n),'-c',str(ctx*n),'-cmoe','-ngl','99','--fit','off',
           '-ot','per_layer_token_embd.weight=CPU','-t','6','-tb','6','-b','512','-ub','256',
           '--moe-cache-mib',str(a.mib),'--moe-cache-cpu-share',str(a.share)]
    sata_mode = getattr(a,'sata',False)
    plan = getattr(a,'sata_plan',None)
    if sata_mode:
        cmd.extend(['-lm','mmap','--moe-cache-host-mib',str(a.host_mib)])
    if a.pinned:
        cmd.extend(['-lm','none'])
    cmd.extend(['-lv','4'])
    result = dict(hashes=hashes, cmd=cmd, rounds=[], samples=[], trace=a.trace)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0')
    env.pop('LLAMA_Q4_SATA_PLAN',None)
    env.pop('LLAMA_Q4_SATA_STORE',None)
    store = getattr(a,'sata_store',None)
    env.pop('LLAMA_Q4_WINDOW_MIB',None)
    budget = getattr(a,'window_mib',None)
    if budget is not None:
        env['LLAMA_Q4_WINDOW_MIB'] = str(budget)
        result['window_mib'] = budget
    if store:
        env['LLAMA_Q4_SATA_STORE'] = str(store.resolve())
        result['store_map_sha'] = sha(str(store)+'.map')
    if sata_mode:
        env['LLAMA_MOE_CACHE_DIRECT_IO'] = '0'
        result['direct_io'] = False
        if plan:
            env['LLAMA_Q4_SATA_PLAN'] = str(plan.resolve())
            result['plan_sha'] = sha(plan)
    env['LLAMA_Q4_STATS'] = '1' if a.observe else '0'
    result['observe'] = a.observe
    result['cost_ns'] = getattr(a, 'cost_ns', None)
    env.pop('LLAMA_Q4_COST_NS', None)
    if result['cost_ns']:
        env['LLAMA_Q4_COST_NS'] = result['cost_ns']
    if a.host:
        env['LLAMA_MOE_CACHE_IN_GRAPH'] = '0'
    result['in_graph_env'] = env.get('LLAMA_MOE_CACHE_IN_GRAPH')
    env.pop('LLAMA_MOE_CACHE_TRACE', None)
    if a.trace:
        env['LLAMA_MOE_CACHE_TRACE'] = str(folder/'route.bin')
    stop = threading.Event()
    watcher = threading.Thread(target=monitor,args=(stop,result['samples']))
    log = folder/'server.log'
    win = os.name == 'nt'
    with log.open('wb') as f:
        phases = Phases(result, getattr(a,'measurement','warm-cache'), a.model, store)
        proc = sp.Popen(cmd, stdout=f, stderr=f, env=env,
                        creationflags=sp.CREATE_NEW_PROCESS_GROUP if win else 0)
        watcher.start()
        try:
            deadline = clock()+900
            while True:
                if proc.poll() is not None or clock()>deadline:
                    raise RuntimeError('server unavailable')
                try:
                    with http.open(url+'/health', timeout=2) as response:
                        if json.load(response).get('status') == 'ok':
                            break
                except OSError:
                    pass
                time.sleep(.5)
            phases.mark('startup')
            text = getattr(a,'prompt_text',' Explain how a cache handles repeated requests.')
            with post(url+'/tokenize',dict(content=text)) as r:
                unit = json.load(r)['tokens']
            prompt = (unit*math.ceil(ctx/len(unit)))[:ctx-128]
            result['prompt_sha'] = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
            phases.mark("tokenize")
            with concurrent.futures.ThreadPoolExecutor(n) as pool:
                for i in range(a.rounds+1):
                    barrier = threading.Barrier(n)
                    t = clock()
                    jobs = [pool.submit(stream,url,prompt,barrier) for _ in range(n)]
                    rows = [j.result() for j in jobs]
                    result['rounds'].append(dict(warmup=i==0, rows=rows, start=t,
                                                 total_tps=n*64/(clock()-t), end=clock()))
                    phases.mark('warmup' if not i else f'round-{i}')
            summarize(result)
        except Exception as exc:
            phases.mark('failed')
            result['error'] = str(exc)
        finally:
            stop.set()
            watcher.join()
            if proc.poll() is None:
                proc.send_signal(signal.CTRL_BREAK_EVENT if win else signal.SIGINT)
                try:
                    proc.wait(60)
                except sp.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    phases.mark('shutdown')
    if hasattr(a,'model_identity'):
        result.update(model_identity=a.model_identity, digest_source='record' if a.model_digest else 'full')
        if identity(a.model) != a.model_identity:
            result['error'] = 'model changed during benchmark'
    result['exit'] = proc.returncode
    raw = log.read_text(errors='replace')
    if sata_mode:
        markers = re.findall(r'q4_sata_v1 suggested=(\d+) resident=(\d+) submitted=(\d+) dropped=(\d+) bytes=(\d+) issued=(\d+)',raw)
        if plan and len(markers)==1:
            hits,resident,sent,dropped,size,issued = map(int,markers[0])
            result['sata'] = dict(suggested=hits,resident=resident,submitted=sent,dropped=dropped,
                                  hint_bytes=size,issued=issued)
            if hits!=resident+sent+dropped or issued!=sent or (not issued and budget is None):
                result.setdefault('error','inactive or incomplete SATA hints')
        elif plan or markers:
            result.setdefault('error','missing or unexpected SATA report')
        windows = re.findall(r'q4_window_v1 retreats=(\d+) demand=(\d+) bypass=(\d+) suppressed=(\d+) checked=(\d+) correct=(\d+)',raw)
        if budget is not None and len(windows)==1:
            retreats,d,b,s,k,c = map(int,windows[0])
            result['window'] = dict(retreats=retreats,logical_demand_bytes=d,bypassed_experts=b,suppressed=s,checked=k,correct=c)
            if c>k or k>result.get('sata',{}).get('submitted',0) or s>result.get('sata',{}).get('dropped',0):
                result.setdefault('error','inconsistent window counters')
        elif windows or budget:
            result.setdefault('error','missing or unexpected window report')
        copies = re.findall(r'q4_store_v1 verified=(\d+) copied=(\d+)',raw)
        if store and len(copies)==1:
            verified,copied = map(int,copies[0])
            result['store'] = dict(verified=verified,copied=copied)
            if not verified or not copied:
                result.setdefault('error','inactive replica')
        elif store or copies:
            result.setdefault('error','missing or unexpected replica report')
        result['storage'] = re.findall(r'device misses: host hits = .*',raw)
    result['cache'] = stats(raw)
    result['paths'] = observer(raw)
    markers = re.findall(r'q4_cost_v1 evaluated=(\d+) changed=(\d+)',raw)
    if result['cost_ns']:
        if len(markers)!=1:
            result.setdefault('error','missing or ambiguous cost marker')
        else:
            evaluated,changed = map(int,markers[0])
            result['cost_counts'] = dict(evaluated=evaluated,changed=changed)
            if changed>evaluated:
                result.setdefault('error','invalid cost counts')
    elif markers:
        result.setdefault('error','unexpected active policy')
    if a.observe and a.mib:
        err = check_paths(result['paths'],a.host or a.trace,a.require_graph)
        if err:
            result.setdefault('error',err)
    if a.trace and (not (folder/'route.bin').exists() or (folder/'route.bin').stat().st_size<=16):
        result.setdefault('error','missing or empty trace')
    if proc.returncode:
        result.setdefault('error', f'server exit {proc.returncode}')
    s = result['samples']
    result['peak_mib'] = max((x[1] for x in s if x[1] is not None),default=None)
    for k,key in enumerate(['rx','tx'],2):
        result[key+'_kb_est'] = (sum((y[0]-x[0])*(x[k]+y[k])/2 for x,y in zip(s,s[1:]))
                                 if len(s)>1 and all(x[k] is not None for x in s) else None)
    if a.compare:
        other = json.loads((a.compare/folder.name/'result.json').read_text())
        if (hashes['model'],result.get('prompt_sha')) != (other['hashes']['model'],other.get('prompt_sha')):
            result['error'] = 'incompatible reference'
        elif not (other.get('error') or result.get('error')):
            def outputs(data):
                return [x['ids'] for r in data['rounds'][1:] for x in r['rows']]
            result['match'] = outputs(result)==outputs(other)
    (folder/'result.json').write_text(json.dumps(result,indent=2))
    print(folder,result.get('error','ok'),result.get('match'))
    return not result.get('error') and (not a.compare or result.get('match') is True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('server')
    p.add_argument('model')
    p.add_argument('out',type=Path)
    p.add_argument('--measurement', choices=['warm-cache','device-io'], default='warm-cache')
    p.add_argument('--model-digest', type=Path)
    p.add_argument('--compare',type=Path)
    p.add_argument('--sata',action='store_true')
    p.add_argument('--window-mib',type=int)
    p.add_argument('--sata-plan',type=Path)
    p.add_argument('--sata-store',type=Path)
    p.add_argument('--host-mib',type=int,default=4096)
    p.add_argument('--quick',action='store_true')
    p.add_argument('--prompt-file',type=Path)
    p.add_argument('--pinned',action='store_true')
    p.add_argument('--require-graph',action='store_true')
    p.add_argument('--observe',action='store_true')
    p.add_argument('--host',action='store_true')
    p.add_argument('--trace',action='store_true')
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--mib',type=int,default=0)
    p.add_argument('--share',type=float,default=0)
    a = p.parse_args()
    if a.prompt_file:
        a.prompt_text = a.prompt_file.read_text(encoding='utf-8')
        if not a.prompt_text.strip():
            p.error('empty prompt')
    if a.sata_store and (not a.sata or a.trace or not a.sata_store.is_file() or not Path(str(a.sata_store)+'.map').is_file() or a.host_mib<=0):
        p.error('need --sata with a store, its .map file and host cache, without trace')
    if a.window_mib is not None and (not a.sata_plan or not 0<=a.window_mib<=256):
        p.error('--window-mib requires --sata-plan and 0..256 MiB')
    if a.sata_plan and (not a.sata or a.trace or not a.sata_plan.is_file()):
        p.error('a valid --sata-plan requires --sata without --trace')
    if a.sata:
        if a.pinned or a.host_mib<0 or a.mib<=0 or a.share:
            p.error('SATA requires mmap, positive device cache, nonnegative host cache, zero share')
        a.host = a.observe = True
    if a.require_graph and (not a.observe or not a.mib or a.trace or a.host):
        p.error('--require-graph needs --observe and positive cache without --host or --trace')
    if a.trace and not a.mib:
        p.error('--trace needs positive cache')
    if a.rounds<1 or a.mib<0 or not 0<=a.share<=1:
        p.error('invalid parameters')
    if a.measurement == 'device-io' and not a.model_digest:
        p.error('device-io requires --model-digest from measure.py')
    try:
        data = digest(a.model, a.model_digest)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    a.model_identity = data['identity']
    hashes = dict(server=sha(a.server),model=data['sha256'])
    a.out.mkdir(parents=True)
    for tool in (['nvidia-smi','-q'],[a.server,'--version']):
        try:
            with (a.out/('gpu.txt' if len(tool)==2 and tool[1]=='-q' else 'version.txt')).open('wb') as f:
                sp.run(tool,stdout=f,stderr=sp.STDOUT,timeout=15)
        except (OSError,sp.SubprocessError):
            pass
    ok = True
    for ctx in ([4096] if a.quick else [4096,32768,131072]):
        for n in ([1] if a.quick else [1,2]):
            ok &= run(a,hashes,ctx,n)
    raise SystemExit(0 if ok else 1)
