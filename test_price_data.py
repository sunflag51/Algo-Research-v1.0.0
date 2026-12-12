import unittest
from datetime import date, datetime, timezone, timedelta
from types import SimpleNamespace
from unittest.mock import Mock
import pandas as pd
import numpy as np
from engine import demo_daily
from price_data import *

class TestPriceData(unittest.TestCase):
    def setUp(self):
        self.d=demo_daily()
        self.start=self.d.index[0].date()
        self.end=self.d.index[-1].date()
    def fake(self, history=(), download=()):
        h=Mock(side_effect=list(history)); dl=Mock(side_effect=list(download))
        return SimpleNamespace(Ticker=Mock(return_value=SimpleNamespace(history=h)),download=dl,__version__='test'),h,dl
    def test_symbol(self):
        self.assertEqual(normalize_ticker(' spy '),'SPY'); self.assertEqual(normalize_ticker('7203'),'7203.T'); self.assertEqual(normalize_ticker('285A'),'285A.T')
        for x in ['','SPY QQQ','SPY,QQQ']:
            with self.assertRaises(PriceFetchError): normalize_ticker(x)
    def test_local_dates(self):
        now=datetime(2026,12,12,1,tzinfo=timezone.utc)
        self.assertEqual(date_range('SPY',date(2026,12,12),now)[1],date(2026,12,10))
        self.assertEqual(date_range('7203.T',date(2026,12,12),now)[1],date(2026,12,11))
        self.assertEqual(date_range('SPY',date(2026,11,1),now)[1],date(2026,11,1))
    def test_flat(self):
        pd.testing.assert_frame_equal(prepare_daily(self.d,'SPY',self.start,self.end),self.d,check_freq=False)
    def test_multi_column_orders(self):
        for first in [True,False]:
            d=self.d.copy(); d.columns=pd.MultiIndex.from_tuples([(c,'SPY') if first else ('SPY',c) for c in d.columns])
            pd.testing.assert_frame_equal(prepare_daily(d,'SPY',self.start,self.end),self.d,check_freq=False)
    def test_wrong_ticker(self):
        d=self.d.copy(); d.columns=pd.MultiIndex.from_tuples([(c,'QQQ') for c in d.columns])
        with self.assertRaises(ValueError): prepare_daily(d,'SPY',self.start,self.end)
    def test_filter_future(self):
        d=self.d.copy(); d.index=d.index.tz_localize('America/New_York'); end=self.d.index[-2].date()
        result=prepare_daily(d,'SPY',self.start,end)
        self.assertEqual(result.index[-1].date(),end); self.assertIsNone(result.index.tz)
    def test_quality(self):
        for d in [self.d.iloc[:60], self.d.drop(columns=['Volume']), self.d.assign(Close=np.nan), pd.DataFrame()]:
            with self.assertRaises(ValueError): prepare_daily(d,'SPY',self.start,self.end)
    def test_primary(self):
        yf,h,dl=self.fake([self.d]); result,meta=fetch_daily('SPY',self.start,self.end,yf)
        self.assertEqual(len(result),220); self.assertTrue(meta['repair']); self.assertEqual(h.call_count,1); dl.assert_not_called()
        kw=h.call_args.kwargs; self.assertTrue(kw['auto_adjust']); self.assertTrue(kw['raise_errors']); self.assertEqual(kw['end'],str(self.end+timedelta(days=1)))
    def test_repair_fallback(self):
        yf,h,dl=self.fake([ValueError('repair failed'),self.d]); _,meta=fetch_daily('SPY',self.start,self.end,yf)
        self.assertFalse(meta['repair']); self.assertEqual(len(meta['attempts']),2); dl.assert_not_called()
    def test_missing_scipy_fallback(self):
        yf,h,dl=self.fake([ModuleNotFoundError("No module named 'scipy'"),self.d])
        result,meta=fetch_daily('SPY',self.start,self.end,yf)
        self.assertFalse(meta['repair']); self.assertEqual(len(result),220)
        self.assertIn('依存ライブラリ不足',meta['attempts'][0]); self.assertIn('scipy',meta['attempts'][0]); dl.assert_not_called()
    def test_repair_requirements(self):
        from pathlib import Path
        req=Path(__file__).with_name('requirements.txt').read_text()
        self.assertIn('yfinance[repair]',req)
        self.assertTrue(any(line.startswith('scipy>=') for line in req.splitlines()))
        self.assertTrue(any(line.startswith('scikit-learn>=') for line in req.splitlines()))
    def test_download_fallback(self):
        yf,h,dl=self.fake([pd.DataFrame(),ValueError('bad')],[self.d]); _,meta=fetch_daily('SPY',self.start,self.end,yf)
        self.assertEqual(meta['method'],'一括取得・修復あり'); self.assertEqual(dl.call_count,1)
    def test_rate_limit(self):
        yf,h,dl=self.fake([Exception('429 Too Many Requests')]);
        with self.assertRaises(PriceFetchError) as ctx: fetch_daily('SPY',self.start,self.end,yf)
        self.assertEqual(h.call_count,1); dl.assert_not_called(); self.assertIn('取得制限',str(ctx.exception.attempts))
    def test_failure_no_fake(self):
        yf,h,dl=self.fake([pd.DataFrame(),TimeoutError('timed out')],[pd.DataFrame()])
        with self.assertRaises(PriceFetchError) as ctx: fetch_daily('SPY',self.start,self.end,yf)
        self.assertEqual(len(ctx.exception.attempts),3); self.assertIn('通信エラー',str(ctx.exception.attempts))
    def test_lag(self):
        yf,h,dl=self.fake([self.d.iloc[:-10]]); _,meta=fetch_daily('SPY',self.start,self.end,yf)
        self.assertGreater(meta['lag_days'],4)

if __name__=='__main__': unittest.main()
