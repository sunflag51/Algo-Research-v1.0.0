import unittest
import pandas as pd
import numpy as np
from engine import demo_daily, indicators, clean_daily
from focus import comparison
from exit_lab import exit_comparison,CONFIG,BASE,METHODS,HOLD

class ExitTests(unittest.TestCase):
    def setUp(self):
        self.d=clean_daily(demo_daily()); self.s,self.logs,self.eq,self.daily,self.begin=exit_comparison(self.d)
    def test_baseline_exact(self):
        old,logs,eq,begin=comparison(indicators(self.d,10,30,20),CONFIG)
        self.assertEqual(self.begin,begin)
        pd.testing.assert_series_equal(self.eq[BASE],eq['高値突破'],check_names=False)
        pd.testing.assert_series_equal(self.eq[HOLD],eq[HOLD])
        pd.testing.assert_frame_equal(self.logs[BASE],logs['高値突破'])
    def test_rules_and_execution(self):
        for k,z in self.daily.items():
            self.assertEqual(z.equity.iloc[0],10000)
            for i in range(1,len(z)):
                r=z.iloc[i]; prev=z.iloc[i-1]
                if r.execution=='仮想買い':
                    self.assertEqual(prev.target,1)
                    self.assertAlmostEqual(r['fill'],r.Open*1.0005)
                    if i>1:
                        self.assertGreater(prev.Close,prev.prior_high); self.assertGreaterEqual(prev.RVOL,1.5)
                elif r.execution=='仮想売り':
                    self.assertEqual(prev.target,0); self.assertAlmostEqual(r['fill'],r.Open*.9995)
            row=self.s[self.s['方式']==k].iloc[0]
            self.assertEqual(row['完了取引数']+row['未決済'],row['仮想買い回数'])
    def test_prefix_no_lookahead(self):
        _,_,e,_,_=exit_comparison(self.d.iloc[:170])
        pd.testing.assert_frame_equal(e,self.eq.loc[e.index])
    def test_stop_uses_execution_open(self):
        ix=pd.bdate_range('2024-01-01',periods=80)
        d=pd.DataFrame({'Open':100.,'High':101.,'Low':90.,'Close':100.,'Volume':1000.},index=ix)
        # Breakout on day 40, buy 110 next day; close 103 triggers 5% threshold but not low20.
        d.iloc[40]=[100,109,99,108,2000]; d.iloc[41]=[110,111,102,103,1000]; d.iloc[42]=[99,101,98,100,1000]
        s,logs,eq,daily,b=exit_comparison(d)
        k=list(METHODS)[-1]; z=daily[k]
        self.assertEqual(z.loc[ix[41],'signal'],'売り条件'); self.assertEqual(z.loc[ix[42],'execution'],'仮想売り')
        self.assertEqual(z.loc[ix[41],'reason'],'購入約定価格から5%以上下落')
        self.assertEqual(daily[BASE].loc[ix[41],'signal'],'保有継続')
        self.assertLess(logs[k].iloc[0]['損益%'],-5)

if __name__=='__main__': unittest.main()
