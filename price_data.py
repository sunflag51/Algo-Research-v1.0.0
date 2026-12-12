"""日米株式用。外部データは独立照合なし。"""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
from engine import clean_daily


def normalize_ticker(ticker):
    t=ticker.strip().upper()
    if not t: raise ValueError('銘柄コードを入力してください')
    if len(t)==4 and t.isdigit(): t+='.T'
    return t


def cutoff_date(ticker, asof, now=None):
    tz=ZoneInfo('Asia/Tokyo' if ticker.endswith('.T') else 'America/New_York')
    today=(now.astimezone(tz) if now else datetime.now(tz)).date()
    return min(asof,today-timedelta(days=1))


def acquire(ticker, start, cutoff, yf=None):
    if yf is None:
        import yfinance as yf
    ticker=normalize_ticker(ticker)
    opts=dict(start=str(start),end=str(cutoff+timedelta(days=1)),interval='1d',auto_adjust=True,timeout=20)
    attempts=[]
    for method,repair,individual in [('個別取得・修復あり',True,True),('個別取得・修復なし',False,True),('一括取得・修復あり',True,False)]:
        try:
            if individual:
                raw=yf.Ticker(ticker).history(**opts,repair=repair,raise_errors=True,actions=False)
            else:
                raw=yf.download(ticker,**opts,repair=repair,progress=False,threads=False)
            if raw is None or raw.empty: raise ValueError('価格データなし')
            if isinstance(raw.columns,pd.MultiIndex):
                for level in range(raw.columns.nlevels):
                    if ticker in raw.columns.get_level_values(level):
                        raw=raw.xs(ticker,axis=1,level=level); break
                else: raise ValueError('銘柄列が見つかりません')
            raw=raw.copy(); ix=pd.DatetimeIndex(raw.index)
            if ix.tz is not None: ix=ix.tz_localize(None)
            raw.index=ix.normalize()
            d=clean_daily(raw.loc[(raw.index>=pd.Timestamp(start)) & (raw.index<=pd.Timestamp(cutoff))])
            lag=(cutoff-d.index[-1].date()).days
            # 休日も含む暦日差。古いデータを当日データと表示しない。
            if lag>7: raise ValueError(f'最終足が古すぎます（{lag}暦日）')
            attempts.append(f'{method}：成功（{len(d)}本）')
            return d,dict(method=method,repair=repair,attempts=attempts,version=getattr(yf,'__version__','不明'),start=str(start),cutoff=str(cutoff),lag_days=lag)
        except Exception as e:
            msg=f'{type(e).__name__}：{e}'; attempts.append(f'{method}：{msg}')
            if 'ratelimit' in msg.lower() or 'too many requests' in msg.lower() or '429' in msg: break
    raise ValueError(' / '.join(attempts))
