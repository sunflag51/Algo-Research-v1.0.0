import unittest
import pandas as pd
import numpy as np
from engine import *

class TestLab(unittest.TestCase):
    def setUp(self): self.d=clean_daily(demo_daily()); self.a=indicators(self.d)
    def test_demo(self): self.assertEqual(len(self.d),220)
    def test_high_excludes_today(self): self.assertAlmostEqual(self.a.prior_high.iloc[20],self.d.High.iloc[:20].max())
    def test_volume_excludes_today(self): self.assertAlmostEqual(self.a.RVOL.iloc[20],self.d.Volume.iloc[20]/self.d.Volume.iloc[:20].mean())
    def test_prefix(self):
        p=indicators(self.d.iloc[:120]); pd.testing.assert_frame_equal(p,self.a.iloc[:120])
        for r in RULES: pd.testing.assert_frame_equal(decisions(p,r),decisions(self.a,r).iloc[:120])
    def test_next_open(self):
        for r in RULES:
            s=decisions(self.a,r); b=backtest(self.a,s)
            self.assertEqual(b.execution.iloc[0],'なし')
            np.testing.assert_array_equal((b.shares.iloc[1:]>0).astype(int),s.target.iloc[:-1])
            for i in range(1,len(b)):
                if b.execution.iloc[i]=='仮想買い': self.assertAlmostEqual(b.fill.iloc[i],self.a.Open.iloc[i]*1.0005)
    def test_cost(self):
        s=pd.DataFrame({'target':1},index=self.a.index); b=backtest(self.a,s); b0=backtest(self.a,s,fee_bps=0,slip_bps=0)
        self.assertLess(b.equity.iloc[-1],b0.equity.iloc[-1])
    def test_duplicate(self):
        with self.assertRaises(ValueError): clean_daily(pd.concat([self.d,self.d.iloc[:1]]))
    def test_missing(self):
        d=self.d.copy(); d.iloc[2,0]=np.nan
        with self.assertRaises(ValueError): clean_daily(d)
    def test_bad_high(self):
        d=self.d.copy(); d.iloc[2,1]=1
        with self.assertRaises(ValueError): clean_daily(d)
    def test_execution_sizes(self):
        for q in [12,1200,5000]:
            d,s=execution_demo(q,.1)
            self.assertEqual(d.TWAP.sum(),q); self.assertEqual(d['VWAP型'].sum(),q)
            self.assertLessEqual(d['POV型'].sum(),q); self.assertEqual(d['POV型'].iloc[0],0)
            self.assertTrue((s['仮想執行株数']+s['未執行株数']==q).all())
    def test_pov_previous(self):
        d,_=execution_demo(5000,.1,'後半に急騰')
        np.testing.assert_array_equal(d['POV型'].iloc[1:].to_numpy(),(d['市場出来高'].iloc[:-1]*.1).astype(int).to_numpy())
    def test_vwap_preplanned(self):
        a,_=execution_demo(1200,.1,'通常'); b,_=execution_demo(1200,.1,'後半に急落')
        pd.testing.assert_series_equal(a['VWAP型'],b['VWAP型'])

if __name__=='__main__': unittest.main()
