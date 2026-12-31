from pathlib import Path
import tempfile
import unittest

from sata import fetch, index, pack, predict, replay, routes, train, Tier
from sata_fixture import fixture


class TestSata(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temp.name)/'fixture'
        fixture(cls.folder)
        cls.model = cls.folder/'layout.gguf'
        cls.idx = index(cls.model)
        cls.rows = routes(cls.folder/'fixture.trace')[2]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_offsets(self):
        self.assertEqual(len(self.idx),32)
        with self.model.open('rb') as f:
            for l,e in self.idx:
                import struct
                data = fetch(f,self.idx[l,e])
                self.assertEqual(len(data),3*65536)
                self.assertEqual(struct.unpack_from('<f',data)[0],l*1000000+e*16384)
            with self.assertRaises(EOFError):
                fetch(f,[(self.model.stat().st_size-1,2)])

    def test_confidence(self):
        self.assertFalse(train(self.rows[:2]))
        tree = train(self.rows[:96])
        self.assertEqual(predict(tree,0,[0,1]),(1,2))
        self.assertIsNone(predict(tree,1,[0]))
        self.assertFalse(train([(0,[0]),(2,[1])]*10))

    def test_eviction(self):
        t = Tier(2)
        t.put(1,b'a')
        t.put(2,b'b')
        t.get(1)
        t.put(3,b'c')
        t.put(4,b'xyz')
        self.assertEqual(list(t.data),[1,3])
        self.assertEqual(t.used,2)
        with self.assertRaises(ValueError):
            Tier(-1)

    def test_hierarchy(self):
        n = 3*65536
        rows = [(0,[0]),(0,[0]),(0,[1]),(0,[0])]
        r = replay(self.model,self.idx,rows,{},n,2*n)
        self.assertEqual((r['device'],r['host'],r['bytes']),(1,1,2*n))
        other = replay(self.model,self.idx,rows,{},0,0)
        self.assertEqual(r['sha256'],other['sha256'])
        self.assertEqual(other['bytes'],4*n)

    def test_cluster(self):
        dest = self.folder/'pack'
        packed = pack(self.model,self.idx,self.rows[:96],dest)
        with self.assertRaises(FileExistsError):
            pack(self.model,self.idx,self.rows[:96],dest)
        self.assertTrue(all(r[0][0]%4096==0 for r in packed.values()))
        base = replay(self.model,self.idx,self.rows[96:],{},0,0)
        other = replay(dest,packed,self.rows[96:],train(self.rows[:96]),0,0)
        self.assertEqual(other['sha256'],base['sha256'])
        self.assertGreater(other['wasted_bytes'],0)
        self.assertGreater(other['useful'],0)
        self.assertLess(other['reads'],base['reads'])

    def test_q4(self):
        import gguf
        import numpy as np
        path = self.folder/'q4.gguf'
        writer = gguf.GGUFWriter(path,'llama')
        expected = [b'']*4
        qtype = gguf.GGMLQuantizationType.Q4_0
        rng = np.random.default_rng(42)
        for name in ('gate','up','down'):
            t = gguf.quantize(rng.standard_normal((4,64,128),dtype=np.float32),qtype)
            writer.add_tensor('blk.0.ffn_'+name+'_exps.weight',t,raw_dtype=qtype)
            for i in range(4):
                expected[i] += t[i].tobytes()
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        idx = index(path)
        target = self.folder/'packed-q4'
        packed = pack(path,idx,[(0,[1,3])],target)
        with target.open('rb') as f:
            for i in range(4):
                self.assertEqual(fetch(f,packed[0,i]),expected[i])
