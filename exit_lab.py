"""売却条件の比較実験。元の engine / focus は変更しない。"""
import numpy as np
import pandas as pd
from engine import indicators, decisions, backtest, RULES
from focus import comparison, trade_log, measures, TRADE_COLUMNS

TICKERS=['SPY','XLK','XLC','XLP','WMT','DIS','NVDA','META','GOOG']
CONFIG=dict(fast=10,slow=30,window=20,rvol=1.5,fee_bps=10,slip_bps=5,years=5)
METHODS={
    'A 基本20日安値':'20日安値割れ',
    'B 早期10日安値':'10日安値割れ',
    'C 長期30日安値':'30日安値割れ',
    'D 30日平均線':'30日移動平均線割れ',
    'E 20日安値＋5%':'20日安値割れ または 購入約定価格から5%以上下落',
}
BASE=next(iter(METHODS)); HOLD='同じ開始日の買い持ち'


def exit_comparison(d):
    """全方式は旧比較の共通開始日・開始時目標を引継ぎ。その後売却式だけ変更。
    Eの5%は実際の仮想約定価格を基準に終値判定。日中逆指値ではない。
    """
    a=indicators(d,10,30,20)
    # Reuse original common start and buy-and-hold to preserve v1.2.0 exactly.
    old,_,eq0,begin=comparison(a,CONFIG)
    if begin is None: raise ValueError('共通開始日のための日足不足')
    first=a.index.get_loc(begin)-1
    a['low10']=a.Low.shift(1).rolling(10).min()
    a['low30']=a.Low.shift(1).rolling(30).min()
    x=a.iloc[first:].copy()
    orig=decisions(a,RULES[1],CONFIG['rvol']).iloc[first:].copy()
    rows=[]; logs={}; daily={}; curves={}
    for name,description in METHODS.items():
        if name==BASE:
            sig=orig.copy()
        else:
            sig=orig.iloc[:1].copy(); holding=bool(sig.target.iloc[0]); entry=None; records=[]
            for i in range(1,len(x)):
                r=x.iloc[i]
                # actual next-open entry, not previous signal close; fixed until exit
                if holding and entry is None:
                    entry=float(r.Open)*(1+CONFIG['slip_bps']/10000)
                buy=bool(pd.notna(r.RVOL) and r.Close>r.prior_high and r.RVOL>=CONFIG['rvol'])
                low20=bool(r.Close<r.prior_low)
                stop=bool(entry is not None and r.Close<=entry*.95)
                if name.startswith('B'): sell=bool(r.Close<r.low10)
                elif name.startswith('C'): sell=bool(r.Close<r.low30)
                elif name.startswith('D'): sell=bool(r.Close<r.MA_slow)
                else: sell=low20 or stop
                reason='買い条件未成立'; signal='待機'
                if holding and sell:
                    signal='売り条件'; holding=False; entry=None
                    reason=description if not name.startswith('E') else ('20日安値割れ・5%下落の両方' if low20 and stop else '20日安値割れ' if low20 else '購入約定価格から5%以上下落')
                elif holding:
                    signal='保有継続'; reason='売り条件未成立'
                elif buy:
                    holding=True; signal='買い条件'; reason='直前の高値を終値で突破、出来高条件も達成'
                records.append((signal,reason,int(holding),True))
            sig=pd.concat([sig,pd.DataFrame(records,index=x.index[1:],columns=orig.columns)])
        z=backtest(x,sig,10000,CONFIG['fee_bps'],CONFIG['slip_bps']); t=trade_log(z,sig,CONFIG['fee_bps'])
        curves[name]=z.equity; logs[name]=t
        daily[name]=pd.concat([x[['Open','High','Low','Close','RVOL','prior_high','prior_low','low10','low30','MA_slow']],sig,z],axis=1)
        m=measures(z.equity,t,(z.execution=='仮想買い').sum(),z.shares.iloc[-1]>0)
        rows.append({'方式':name,**m})
    curves[HOLD]=eq0[HOLD]; rows.append(old.loc[old['方式']==HOLD].iloc[0].to_dict())
    s=pd.DataFrame(rows); base=s.iloc[0]
    s['基本型との差・損益pt']=s['期間損益%']-base['期間損益%']
    s['基本型との差・最大下落pt']=s['最大下落%']-base['最大下落%']
    # buy opportunity days may differ because exit changes holding state
    return s,logs,pd.DataFrame(curves),daily,begin
