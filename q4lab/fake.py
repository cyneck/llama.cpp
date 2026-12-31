#!/usr/bin/env python3
"""CPU fixture, synthetic responses only."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import sys
import os


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.send_response(200)
        self.end_headers()
        if self.path=='/tokenize':
            self.wfile.write(b'{"tokens":[1,2]}')
            return
        assert len(d['prompt'])+128 in (4096,32768,131072)
        assert d['seed']==42 and not d['cache_prompt']
        for i in range(d['n_predict']):
            self.wfile.write(b'data: {"tokens":[7]}\n\n')
        self.wfile.write(b'data: {"tokens":[],"stop":true}\n\n')


if "--version" in sys.argv:
    print("fixture")
    sys.exit()
try:
    ThreadingHTTPServer(('127.0.0.1',int(sys.argv[sys.argv.index('--port')+1])),Handler).serve_forever()
except KeyboardInterrupt:
    if os.getenv('LLAMA_Q4_SATA_STORE'):
        print('q4_store_v1 verified=96 copied=4096')
    if os.getenv('LLAMA_Q4_SATA_PLAN') and os.getenv('LLAMA_MOE_CACHE_DIRECT_IO')=='0':
        if 'LLAMA_Q4_WINDOW_MIB' in os.environ:
            print('q4_window_v1 retreats=0 demand=8192 bypass=0 suppressed=0 checked=0 correct=0')
        print('q4_sata_v1 suggested=4 resident=1 submitted=2 dropped=1 bytes=4096 issued=2')
    if os.getenv('LLAMA_Q4_COST_NS') and os.getenv('LLAMA_MOE_CACHE_IN_GRAPH')=='0':
        print('q4_cost_v1 evaluated=2 changed=1')
    if os.getenv('LLAMA_Q4_STATS') == '1':
        for key in ('graph','host_small','host_large'):
            values = '4 2 1 1572864' if key=='host_small' else '0 0 0 0'
            h,m,c,b = values.split()
            print(f'q4_stats_v1 path={key} hits={h} misses={m} cpu={c} bytes={b}')
    print('ubatch <= 8: hits = 4, misses = 2 (1 on the CPU), hit rate = 66.67%, uploaded = 1.50 MiB')
