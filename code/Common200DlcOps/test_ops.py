"""Offline coverage and provenance tests; never submit a job."""
import unittest
from unittest.mock import patch
from collections import Counter
from node import transfer_jobs
from audit import verify_source
from plan import STATE, SEEDS, c, schedule, NODES, WIDTH, VARIANTS, GROUPS


class Scheduling(unittest.TestCase):
    def test_resume(self):
        from resume import receivers, tasks_for, HOSTS, SOXR_HASH, SOXR
        self.assertEqual(c.digest(SOXR),SOXR_HASH)
        todo = [(m,v,i) for m in ('A07','A09','A10') for v in VARIANTS[1:] for i in range(0,200,5)]
        schedule2 = tasks_for(todo,dict.fromkeys(todo,48.))
        self.assertEqual(len(schedule2),4)
        got = [(t['model'],t['variant'],i) for h in schedule2 for t in h for i in t['indices']]
        self.assertEqual(sorted(got), sorted(todo))
        keys = Counter((g['source'],g['variant'],m,i)
                       for rank in range(HOSTS) for m,device,indices,_ in receivers(rank)
                       for i in indices for g in GROUPS if g['source']!=m)
        self.assertEqual(len(keys),105600)
        self.assertEqual(set(keys.values()),{1})

    def test_generation(self):
        lanes = schedule()
        self.assertEqual(len(lanes),192)
        for i, lane in enumerate(lanes):
            self.assertGreater(lane['seconds'],0)
            for task in lane['tasks']:
                rank = i//WIDTH
                self.assertEqual(rank<5,task['model']=='S02')
                self.assertEqual(rank==5,task['model']=='S01')
        want = Counter({(m,v):200 for m in c.SOURCES for v in VARIANTS})
        got = Counter((t['model'],t['variant']) for l in lanes for t in l['tasks'] for i in t['indices'])
        self.assertEqual(got,want)

    def test_transfer(self):
        keys = Counter((g['source'],g['variant'],m,i)
                       for rank in range(NODES) for m,device,indices,_ in transfer_jobs(rank)
                       for i in indices for g in GROUPS if g['source']!=m)
        self.assertEqual(len(keys),105600)
        self.assertEqual(set(keys.values()),{1})
        self.assertEqual({m for _,_,m,_ in keys},set(c.RECEIVERS))

    def test_protocol(self):
        seeds = [c.BASE['seed'],*SEEDS.values()]
        self.assertEqual(len({s+i for s in seeds for i in range(200)}),600)
        for name,s in SEEDS.items():
            folder = STATE/name
            proto = c.read_json(folder/'protocol.json')
            self.assertEqual(proto['base'],{**c.BASE,'seed':s})
            self.assertEqual(proto['groups'],GROUPS)
            self.assertEqual((folder/'validation').resolve(), c.RUN/'validation')

    @unittest.skipUnless((STATE/'local-test'/'attacks').exists(),'optional local smoke fixture')
    def test_source_and_linkage(self):
        g = c.group('A03','ARO-hubert')
        row = c.rows()[0]
        with patch.object(c,'RUN',STATE/'local-test'):
            proto = c.digest(STATE/'seed2'/'protocol.json')
            src = verify_source(g,row,proto,SEEDS['seed2'])
            with self.assertRaises(ValueError):
                verify_source(g,row,proto,SEEDS['seed3'])
            dst = c.read_json(c.RUN/'transfer'/'A04'/'A03'/'ARO-hubert'/row['id']/'result.json')
            self.assertEqual(src['result_sha256'],dst['source_result_sha256'])
            self.assertEqual(src['waveform_sha256'],dst['waveform_sha256'])


if __name__ == '__main__':
    unittest.main()
