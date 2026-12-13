import unittest
import numpy as np
import pandas as pd
from engine import clean_daily,demo_daily,indicators
from study import fair_comparison
from focus import comparison,measures,TRADE_COLUMNS

class FocusTests(unittest.TestCase):
    def setUp(self):
        self.a=indicators(clean_daily(demo_daily()),5,30,20)
        self.settings=dict(fast=5,slow=30,window=20,rvol=1.5,fee_bps=10,slip_bps=5)
    def test_baseline_matches_old(self):
        s,l,e,b=comparison(self.a,self.settings)
        old,start=fair_comparison(self.a,1.5,10,5)
        self.assertEqual(b,start)
        np.testing.assert_allclose(s['期間損益%'],old['損益%'])
        np.testing.assert_allclose(s['最大下落%'],old['最大下落%'])
        self.assertEqual(list(s['仮想買い回数']),list(old['仮想買い回数']))
        for name,t in l.items():
            row=s[s['方式']==name].iloc[0]
            self.assertEqual(row['完了取引数']+row['未決済'],row['仮想買い回数'])
            self.assertEqual(row['勝ち']+row['負け']+row['同値'],len(t))
            for _,r in t.iterrows():
                self.assertLess(r['買い判定日'],r['買い日']);self.assertLess(r['売り判定日'],r['売り日'])
    def test_parameter_variants(self):
        s,l,e,b=comparison(self.a,self.settings,'短期線5・10・20日比較')
        self.assertEqual(len(s),4)
        _,_,base,_=comparison(self.a,self.settings)
        np.testing.assert_allclose(base['トレンド追随'],e['トレンド追随 5日／30日'])
        self.assertTrue((e.iloc[0]==10000).all())
    def test_metrics(self):
        eq=pd.Series([100.,120.,90.,110.],index=pd.date_range('2025-01-01',periods=4))
        t=pd.DataFrame([[None]*9+[20.,20.],[None]*9+[-25.,-30.]],columns=TRADE_COLUMNS)
        m=measures(eq,t,2,False)
        self.assertAlmostEqual(m['最大下落%'],-25.)
        self.assertAlmostEqual(m['PF（確定金額）'],2/3)
        self.assertEqual(m['勝率%'],50.)
        self.assertAlmostEqual(m['シャープ（無リスク0%）'],np.sqrt(252)*eq.pct_change().dropna().mean()/eq.pct_change().dropna().std())
    def test_no_trades_and_flat(self):
        e=pd.Series([100.,100.,100.],index=pd.date_range('2025-01-01',periods=3))
        m=measures(e,pd.DataFrame(columns=TRADE_COLUMNS),0,False)
        for k in ('PF（確定金額）','カルマー','シャープ（無リスク0%）','勝率%'): self.assertTrue(np.isnan(m[k]))
if __name__=='__main__':unittest.main()
