"""Synthetic smoke test, not actual simulation data."""
import csv, json, tempfile, unittest
from pathlib import Path
from check import CASES, METRICS, run, paired

class TestConsistency(unittest.TestCase):
    def test_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            conf={'selection_confirmed':True,'optical_reference_confirmed':True,'cases':{}}
            for case in CASES:
                conf['cases'][case]={}
                for seg in ('short','extended'):
                    path=root/f'{case}_{seg}.csv'
                    start=0 if seg=='short' or case=='flat_pre_k' else 10000
                    end=10750 if seg=='short' else 19950
                    with path.open('w',newline='') as f:
                        w=csv.writer(f); w.writerow(['iteration',*METRICS])
                        for i in range(start,end+1,50):
                            w.writerow([i,*[1+j+i/1000+(0.2 if seg=='extended' else 0) for j in range(5)]])
                    conf['cases'][case][seg]=[{'path':path.name,'columns':{k:k for k in METRICS}}]
            out=root/'result'; run(root,conf,out)
            with (out/'03_Consistency_Summary.csv').open() as f: rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),15)
            for row in rows:
                self.assertEqual(int(row['n']),216 if row['case']=='flat_pre_k' else 16)
                self.assertAlmostEqual(float(row['max_absolute_difference']),.2)
            for name in ['01_Flat_Pre_K_Reproducibility.png','02_Checkpoint_Continuity.png','05_Checkpoint_Splice.csv','06_Source_Coverage.csv']:
                self.assertTrue((out/name).is_file())
            with (out/'05_Checkpoint_Splice.csv').open() as f: rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),10)
            self.assertAlmostEqual(float(rows[0]['excess_change']),.2)
            conf['cases']['mid_pre_k']['extended']=conf['cases']['mid_pre_k']['short']
            with self.assertRaises(ValueError): run(root,conf,root/'bad')
    def test_no_interpolation(self):
        it,x,y=paired({0:1.,50:2.},{25:1.,50:2.},0,50)
        self.assertEqual(it.tolist(),[50])
if __name__=='__main__': unittest.main()
