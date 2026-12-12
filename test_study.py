import unittest
from datetime import date,datetime,timezone
import numpy as np
import pandas as pd
from engine import demo_daily,indicators,clean_daily
from study import features,event_study,fair_comparison,THEMES
from price_data import acquire,normalize_ticker,cutoff_date

class StudyTests(unittest.TestCase):
    def setUp(self):
        self.a=indicators(clean_daily(demo_daily())); self.f=features(self.a)
    def test_prefix(self):
        for n in (100,157,198):
            pd.testing.assert_frame_equal(features(self.a.iloc[:n]),self.f.iloc[:n])
    def test_all_themes(self):
        for t in THEMES:
            for h in (5,10,20):
                s,e=event_study(self.a,self.f,t,h)
                self.assertEqual(len(s),4)
                self.assertEqual(len(e),s.iloc[[0,2]]['件数'].sum())
                for _,r in e.iterrows():
                    i=self.a.index.get_loc(pd.Timestamp(r['観察日']))
                    self.assertAlmostEqual(r['その後騰落率%'],100*(self.a.Close.iloc[i+h]/self.a.Open.iloc[i+1]-1))
                    self.assertLess(i+h,int(len(self.a)*.7) if r['期間']=='前半70%' else len(self.a))
                for _,g in e.groupby('期間'):
                    ii=self.a.index.get_indexer(pd.to_datetime(g['観察日']))
                    self.assertTrue((np.diff(ii)>=h).all())
    def test_future_incomplete(self):
        f=self.f.copy(); f['CMFゼロ上抜け']=False; f.iloc[-1,f.columns.get_loc('CMFゼロ上抜け')]=True
        s,e=event_study(self.a,f,'CMFゼロ上抜け'); self.assertTrue(e.empty); self.assertTrue(pd.isna(s.iloc[2]['方向達成率%']))
    def test_direction(self):
        a=self.a.copy(); f=self.f.copy(); f['株価上昇・CMF低下']=False; f.iloc[40,f.columns.get_loc('株価上昇・CMF低下')]=True
        a.loc[a.index[45],'Close']=a.Open.iloc[41]*.95
        s,e=event_study(a,f,'株価上昇・CMF低下',5,2)
        self.assertEqual(e.iloc[0]['結果'],'方向達成'); self.assertAlmostEqual(e.iloc[0]['その後騰落率%'],-5)
    def test_fair(self):
        s,start=fair_comparison(self.a,1.5,10,5); self.assertEqual(len(s),4)
        i=self.a.index.get_loc(start)
        self.assertAlmostEqual(s.iloc[-1]['損益%'],100*(self.a.Close.iloc[-1]/(self.a.Open.iloc[i]*1.001*1.0005)-1))
    def test_stage_filter(self):
        s,e=event_study(self.a,self.f,'CMFゼロ上抜け',5,2,'下降形（第4候補）')
        self.assertTrue((e['週足参考形状']=='下降形（第4候補）').all())
    def test_stage_prior_week(self):
        f=self.f; first=self.a.index[0]; self.assertEqual(f.iloc[0]['週足参考形状'],'履歴不足')
        for _,g in f.groupby(f.index.to_period('W-FRI')): self.assertEqual(g['週足参考形状'].nunique(),1)

class Fake:
    __version__='test'
    def __init__(self,fail=''): self.fail=fail; self.calls=[]
    def Ticker(self,t): self.calls.append(t); return self
    def history(self,**kw):
        self.calls.append(kw['repair'])
        if self.fail=='429': raise RuntimeError('429 too many requests')
        if self.fail=='repair' and kw['repair']: raise ModuleNotFoundError('scipy')
        return demo_daily()
    def download(self,*a,**kw): return demo_daily()
class PriceTests(unittest.TestCase):
    def test_ticker(self): self.assertEqual(normalize_ticker('7203'),'7203.T')
    def test_cutoff(self): self.assertEqual(cutoff_date('DIS',date(2025,1,20),datetime(2025,1,20,2,tzinfo=timezone.utc)),date(2025,1,18))
    def test_repair(self):
        d,log=acquire('DIS',date(2025,1,6),date(2025,7,1),Fake()); self.assertTrue(log['repair']); self.assertEqual(d.index[-1],pd.Timestamp('2025-07-01'))
    def test_fallback(self):
        d,log=acquire('DIS',date(2025,1,6),date(2025,7,1),Fake('repair')); self.assertFalse(log['repair']); self.assertEqual(len(log['attempts']),2)
    def test_limit(self):
        f=Fake('429')
        with self.assertRaises(ValueError): acquire('DIS',date(2025,1,6),date(2025,7,1),f)
        self.assertEqual(f.calls,['DIS',True])
    def test_stale(self):
        with self.assertRaisesRegex(ValueError,'古すぎ'): acquire('DIS',date(2025,1,6),date(2026,7,1),Fake())
if __name__=='__main__': unittest.main()
