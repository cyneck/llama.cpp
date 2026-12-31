import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

import bench
import measure


class P7(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root/'model'
        self.model.write_bytes(b'abc')
        self.record = self.root/'digest'

    def test_digest(self):
        data = measure.digest(self.model)
        self.record.write_text(json.dumps(data))
        with patch('measure.sha', side_effect=AssertionError):
            self.assertEqual(data, measure.digest(self.model, self.record))
        for bad in [None, dict(data,sha256='xyz')] + [
                dict(data,identity=dict(data['identity'],**{k:-1}))
                for k in ['ino','dev','mtime_ns','size']]:
            self.record.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                measure.digest(self.model,self.record)
        self.record.write_text(json.dumps(data))
        tmp = self.root/'replacement'
        tmp.write_bytes(b'xyz')
        tmp.replace(self.model)
        with self.assertRaises(ValueError):
            measure.digest(self.model,self.record)

    def test_counter(self):
        with patch('measure.counters',side_effect=[(1,512),(3,2048),(0,0),None]):
            p = measure.Phases({},'device-io',self.model,self.model)
            for i in range(3):
                p.mark(str(i))
            self.assertEqual(list(p.devices.values()),[['model','store']])
            self.assertEqual([list(x['device_delta'].values()) for x in p.rows],
                             [[dict(read_ios=2,read_bytes=1536)],[None],[None]])

    def test_batch(self):
        for n in [1,2,64]:
            event = b'data: '+json.dumps(dict(tokens=[7]*(64//n))).encode()+b'\n'
            with patch('bench.post',return_value=io.BytesIO(event*n+b'data: {"stop":true}\n')), \
                 patch('bench.clock',side_effect=range(n+1)):
                row = bench.stream('',[],Mock())
            result = dict(rounds=[dict(warmup=False,rows=[row])])
            bench.summarize(result)
            self.assertEqual(result['client_token_gap_p95_ms'],1000 if n==64 else None)
            self.assertEqual(result['client_sse_gap_count'],n-1)
            self.assertEqual(row['tpot_ms'] is None,n==1)

    @unittest.skipUnless(os.name=='posix','fixture uses a shebang')
    def test_cli(self):
        base = Path(__file__).resolve().parent
        def run(*args,code=0):
            r = subprocess.run([sys.executable,'-B',*args],capture_output=True,timeout=30)
            self.assertEqual(r.returncode,code,r.stdout+r.stderr)
        cmd = [base/'bench.py',base/'fake.py',self.model]
        a,b = self.root/'a',self.root/'b'
        args = ['--quick','--sata','--mib','4096']
        mode = ['--measurement','device-io']
        run(*cmd,a,*args,*mode,code=2)
        run(base/'measure.py',self.model,self.record)
        run(*cmd,a,*args)
        store = self.root/'cluster'
        store.touch()
        (self.root/'cluster.map').touch()
        opts = args+mode+['--model-digest',self.record,'--compare',a,'--sata-store',store]
        run(*cmd,b,*opts)
        path = '4096-1/result.json'
        data = json.loads((b/path).read_text())
        self.assertTrue(data['match'])
        self.assertEqual(data['client_sse_gap_count'],315)
        self.assertEqual(data['request_mean_tpot_p95_ms'],
                         max(r['rows'][0]['tpot_ms'] for r in data['rounds'][1:]))
        self.assertEqual([p['name'] for p in data['measurement']['phases']],
                         ['startup','tokenize','warmup']+[f'round-{i}' for i in range(1,6)]+['shutdown'])
        data['rounds'][1]['rows'][0]['ids'][31] = 2
        (a/path).write_text(json.dumps(data))
        run(*cmd,self.root/'bad',*opts,code=1)
        self.assertFalse(json.loads((self.root/'bad'/path).read_text())['match'])
