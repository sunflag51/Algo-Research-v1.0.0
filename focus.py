"""アルゴリズムの比較。既存の判定・執行エンジンを再利用し、開始日と費用を統一する。"""
import numpy as np
import pandas as pd
from engine import RULES, indicators, decisions, backtest

TRADE_COLUMNS=['買い判定日','買い日','買い価格','買い理由','売り判定日','売り日','売り価格','売り理由','保有営業日数','損益%','確定損益（現地通貨）']


def trade_log(z, sig, fee_bps):
    rows=[]; entry=None; f=fee_bps/10000
    for i in range(1,len(z)):
        r=z.iloc[i]; prev=z.index[i-1]; day=z.index[i]
        if r.execution=='仮想買い':
            entry=(i,str(prev.date()),str(day.date()),float(r['fill']),('共通開始時の既存保有目標を引継ぎ：' if i==1 and sig.signal.iloc[i-1]!='買い条件' else '')+str(sig.reason.iloc[i-1]),float(r.shares*r['fill']*(1+f)))
        elif r.execution=='仮想売り' and entry is not None:
            j,sd,bd,bp,why,cost=entry
            pnl=float(r.cash)-cost
            rows.append([sd,bd,bp,why,str(prev.date()),str(day.date()),float(r['fill']),str(sig.reason.iloc[i-1]),i-j,100*pnl/cost,pnl]); entry=None
    return pd.DataFrame(rows,columns=TRADE_COLUMNS)


def measures(equity, trades, buys, open_pos):
    e=equity.astype(float); returns=e.pct_change().dropna(); elapsed=(e.index[-1]-e.index[0]).days/365.2425
    total=float(e.iloc[-1]/e.iloc[0]-1); cagr=(1+total)**(1/elapsed)-1 if elapsed>0 else np.nan
    dd=float((e/e.cummax()-1).min()); sd=returns.std(ddof=1)
    sharpe=float(np.sqrt(252)*returns.mean()/sd) if len(returns)>1 and pd.notna(sd) and sd>0 else np.nan
    x=trades['損益%']; pnl=trades['確定損益（現地通貨）']; wins=x>0; losses=x<0
    gross_gain=float(pnl[pnl>0].sum()); gross_loss=float(-pnl[pnl<0].sum())
    pf=gross_gain/gross_loss if gross_loss>0 else (np.inf if gross_gain>0 else np.nan)
    return {'期間損益%':100*total,'年率複利%':100*cagr,'最大下落%':100*dd,'シャープ（無リスク0%）':sharpe,'カルマー':cagr/abs(dd) if dd<0 else np.nan,'PF（確定金額）':pf,'仮想買い回数':int(buys),'完了取引数':len(x),'勝ち':int(wins.sum()),'負け':int(losses.sum()),'同値':int((x==0).sum()),'勝率%':100*float(wins.mean()) if len(x) else np.nan,'平均利益%':float(x[wins].mean()),'平均損失%':float(x[losses].mean()),'1取引平均%':float(x.mean()),'未決済':int(open_pos)}


def comparison(a, settings, experiment='基本3方式'):
    """全方式の準備が完了した日の翌始値が共通開始日。既存の保有目標を引き継ぐ。"""
    rv=settings['rvol']; fee=settings['fee_bps']; slip=settings['slip_bps']; slow=int(settings['slow']); window=int(settings['window']); capital=10000.
    basic={r:decisions(a,r,rv) for r in RULES}
    signals=dict(basic)
    if experiment=='短期線5・10・20日比較':
        for fast in (5,10,20):
            if fast<slow:
                d=indicators(a,fast,slow,window)
                signals[f'トレンド追随 {fast}日／{slow}日']=decisions(d,RULES[0],rv)
    elif experiment!='基本3方式':
        raise ValueError('不明な比較方式')
    ready=pd.concat([s.ready for s in signals.values()],axis=1).all(axis=1)
    starts=np.flatnonzero(ready.to_numpy())
    if not len(starts) or starts[0]>=len(a)-1: return pd.DataFrame(),{},pd.DataFrame(),None
    i=int(starts[0]); x=a.iloc[i:]; equities={}; logs={}; rows=[]
    for name,s in signals.items():
        if experiment=='短期線5・10・20日比較' and name in basic: continue
        sig=s.iloc[i:]; z=backtest(x,sig,capital,fee,slip); trades=trade_log(z,sig,fee)
        equities[name]=z.equity; logs[name]=trades
        rows.append({'方式':name,**measures(z.equity,trades,(z.execution=='仮想買い').sum(),z.shares.iloc[-1]>0)})
    # 初期資産は共通判定日の終値時点。翌始値で購入、最終足は時価評価。
    eq=capital*x.Close.iloc[1:]/(x.Open.iloc[1]*(1+slip/10000)*(1+fee/10000))
    eq=pd.concat([pd.Series([capital],index=x.index[:1]),eq]); name='同じ開始日の買い持ち'
    empty=pd.DataFrame(columns=TRADE_COLUMNS); m=measures(eq,empty,1,True)
    rows.append({'方式':name,**m}); equities[name]=eq
    return pd.DataFrame(rows),logs,pd.DataFrame(equities),x.index[1]
