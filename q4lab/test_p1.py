from pathlib import Path
import struct
import json
from calibrate import calibrate
import tempfile
import unittest
from advise import limits, rank
from bench import observer, check_paths
from sweep import read, sweep


def fixture():
    head = b'MCT1'+struct.pack('<7I2d3QIQ',1,1,1,0,5,1,0,1,1,5<<20,5<<20,32,1,1<<20)
    return head+b''.join(struct.pack('<4i',0,1,1,i) for i in [1,1,1,2,3,4,1,1])


class TestP1(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name)/'trace'
        self.path.write_bytes(fixture())

    def test_bounds(self):
        data = fixture()
        for bad in (b'',b'FAIL'+data[4:],data[:-1],data[:84],
                    data[:-4]+struct.pack('<i',-1),data[:-4]+struct.pack('<i',5),
                    data[:-16]+struct.pack('<4i',0,0,1,2),
                    data[:-16]+struct.pack('<4i',1,1,1,2)):
            self.path.write_bytes(bad)
            with self.assertRaises(ValueError):
                read(self.path)

    def test_replay(self):
        trace = read(self.path)
        a,b,c = sweep(trace,[0,2,6],[0])
        self.assertEqual(a['cpu_B_per_token'],1<<20)
        self.assertEqual(b['slots'],[1])
        self.assertEqual(c['uploaded_B_per_token'],1<<19)
        for cap,share in [(-1,0),(4,float('nan')),(2,1.1)]:
            with self.assertRaises(ValueError):
                list(sweep(trace,[cap],[share]))

    def test_observer(self):
        self.assertIsNone(observer(''))
        self.assertEqual(observer('q4_stats_v1 path=graph hits=1 misses=2 cpu=0 bytes=97')[0]['bytes'],97)

    def test_advice(self):
        def sample(kv):
            return dict(total=24576,fixed=16000,kv=kv,state=1024,compute=2048,guard=1024)
        self.assertEqual(list(limits(map(sample,[0,256,0,4096,0]))),[0,0,4096,256,256])
        with self.assertRaises(ValueError):
            list(limits([sample(5000)]))
        fit = dict(base=1,up=10,cpu=20,split=0,overlap=-1)
        rows = rank(read(self.path),6,fit)
        self.assertTrue(all(r['mib']<=6 for r in rows))
        self.assertLess(rows[0]['predicted_ms'],rows[-1]['predicted_ms'])

    def test_fit(self):
        folder = self.path.parent
        with self.assertRaises(ValueError):
            calibrate(folder)
        for i,(up,cpu) in enumerate([(10,0),(5,4),(1,8),(7,0),(4,3),(1,6)]):
            size,share = 2+i//3,[0,.5,.95][i%3]
            name = f'run-{size}-{share:g}'
            (folder/(name+'.trace')).write_bytes(fixture())
            ms = 10+up+cpu*2+int(share>0)-.5*min(up,cpu)
            r = dict(mib=size,share=share,up_mib=up*1024,cpu=cpu*1024,ms=ms,tokens=1)
            (folder/(name+'.json')).write_text(json.dumps(r))
        result = json.loads(json.dumps(calibrate(folder)))
        self.assertAlmostEqual(result['base'],10)
        self.assertAlmostEqual(result['overlap'],-.5)
        self.assertTrue(rank(read(self.path),4,result))
        result['layout'][0] += 1
        with self.assertRaises(ValueError):
            rank(read(self.path),4,result)

    def test_paths(self):
        rows = [dict(path=p,hits=1,misses=2,cpu=1) for p in ('graph','host_small','host_large')]
        self.assertIsNone(check_paths(rows,False,True))
        self.assertTrue(check_paths(rows,True,False))
        rows[0].update(hits=0,misses=0,cpu=0)
        self.assertTrue(check_paths(rows,False,True))
        self.assertIsNone(check_paths(rows,True,False))
        self.assertTrue(check_paths(rows*2,False,False))
