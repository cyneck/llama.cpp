import unittest
from bench import stats
from replay import budget, replay


class Test(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(budget(24,8,4,2,2,1,2),3)
        self.assertEqual(budget(24,8,9,2,2,1,2),1)
        with self.assertRaises(ValueError):
            budget(24,8,16,2,2,1,2)

    def test_stats(self):
        self.assertIsNone(stats(''))
        self.assertEqual(stats('ubatch  > 8: hits = 1, misses = 3 (2 on the CPU), uploaded = 0.50 MiB')[0]['approx_upload_bytes'],524288)

    def test_layers(self):
        rows = [(0,1,[1,1]),(1,1,[1]),(0,1,[1])]
        self.assertEqual(replay(rows,1,32)['bytes'],96)
        self.assertEqual(replay(rows,2,32)['hits'],1)
        self.assertEqual(replay(rows,0,32)['cpu'],3)

    def test_scan(self):
        rows = [(0,1,[i]) for i in [1,1,1,2,3,4,1,1]]
        a,b = [replay(rows,1,32,c) for c in (False,True)]
        self.assertEqual((a['bytes'],b['bytes']),(160,32))
        self.assertEqual(b['hits']+b['misses'],8)
        self.assertEqual(replay(rows,1,32,True,cpu=1)['cpu'],8)
