"""教育用のルールベース取引。注文送信機能なし。"""
import numpy as np
import pandas as pd

RULES = ['トレンド追随','高値突破','平均回帰']
COLS = ['Open','High','Low','Close','Volume']

def clean_daily(df):
    d = df.copy()
    d.columns = [str(c).strip().title() for c in d.columns]
    if 'Date' in d.columns:
        d.index = pd.to_datetime(d.pop('Date'), errors='raise')
    else:
        if not isinstance(d.index,pd.DatetimeIndex): raise ValueError('Date列が必要です')
    if d.index.tz is not None: d.index = d.index.tz_localize(None)
    d.index = d.index.normalize()
    if d.index.has_duplicates: raise ValueError('日付が重複しています')
    d = d.sort_index()[COLS].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(d.to_numpy()).all(): raise ValueError('欠損・非数値があります')
    if (d[COLS[:4]]<=0).any().any() or (d.Volume<0).any(): raise ValueError('不正な価格・出来高')
    if ((d.High<d[['Open','Close','Low']].max(axis=1)) | (d.Low>d[['Open','Close','High']].min(axis=1))).any(): raise ValueError('高値・安値の矛盾')
    if len(d)<61: raise ValueError('日足は61本以上必要です')
    if (d.Close.pct_change().abs()>0.4).any(): raise ValueError('40%超の価格急変。分割・データ品質を確認してください')
    return d

def demo_daily():
    rng=np.random.default_rng(31); n=220
    drift=np.repeat([.0018,-.0025,.0001,.003], [60,55,55,50])
    c=100*np.exp(np.cumsum(drift+rng.normal(0,.012,n)))
    o=np.r_[100,c[:-1]]*np.exp(rng.normal(0,.004,n))
    h=np.maximum(o,c)*(1+rng.uniform(.002,.015,n)); l=np.minimum(o,c)*(1-rng.uniform(.002,.015,n))
    v=rng.integers(600000,1500000,n); v[abs(c/o-1)>.025]*=2
    return pd.DataFrame(dict(Open=o,High=h,Low=l,Close=c,Volume=v),index=pd.bdate_range('2025-01-06',periods=n,name='Date'))

def indicators(d, fast=10, slow=30, window=20):
    a=d.copy(); c=a.Close; v=a.Volume
    a['MA_fast']=c.rolling(fast).mean(); a['MA_slow']=c.rolling(slow).mean()
    a['prior_high']=a.High.shift(1).rolling(window).max(); a['prior_low']=a.Low.shift(1).rolling(window).min()
    a['mean']=c.rolling(window).mean(); sd=c.rolling(window).std(ddof=0)
    a['band_low']=a['mean']-2*sd; a['band_high']=a['mean']+2*sd
    a['RVOL']=v/v.shift(1).rolling(20).mean().replace(0,np.nan)
    spread=(a.High-a.Low).replace(0,np.nan)
    mf=((2*c-a.High-a.Low)/spread).fillna(0)*v
    a['CMF20']=mf.rolling(20).sum()/v.rolling(20).sum().replace(0,np.nan)
    a['OBV20']=100*(np.sign(c.diff()).fillna(0)*v).rolling(20).sum()/v.rolling(20).sum().replace(0,np.nan)
    return a

def decisions(a, rule, rvol=1.5):
    if rule not in RULES: raise ValueError('不明なルール')
    rows=[]; holding=False
    for _,r in a.iterrows():
        if rule==RULES[0]:
            ready=pd.notna(r.MA_slow) and pd.notna(r.MA_fast)
            buy=ready and r.MA_fast>r.MA_slow and r.Close>r.MA_fast
            sell=ready and (r.MA_fast<=r.MA_slow or r.Close<r.MA_slow)
            why='短期線が長期線より上、終値が短期線より上' if buy else ('短期線が長期線以下、または終値が長期線より下' if sell else '上昇条件が揃っていない')
        elif rule==RULES[1]:
            ready=pd.notna(r.prior_high) and pd.notna(r.prior_low) and pd.notna(r.RVOL)
            buy=ready and r.Close>r.prior_high and r.RVOL>=rvol
            sell=ready and r.Close<r.prior_low
            why='直前の高値を終値で突破、出来高条件も達成' if buy else ('直前の安値を終値で割った' if sell else '高値突破・出来高条件の両方は未達')
        else:
            ready=pd.notna(r.band_low) and pd.notna(r['mean'])
            buy=ready and r.Close<r.band_low; sell=ready and r.Close>=r['mean']
            why='終値が平均−2標準偏差より下' if buy else ('終値が平均まで戻った' if sell else '平均への回復を待つ／下方乖離なし')
        signal='待機'
        if not ready: why='計算に必要な履歴不足'
        elif not holding and buy: holding=True; signal='買い条件'
        elif holding and sell: holding=False; signal='売り条件'
        elif holding: signal='保有継続'
        rows.append((signal,why,int(holding),bool(ready)))
    return pd.DataFrame(rows,index=a.index,columns=['signal','reason','target','ready'])

def backtest(a, signals, capital=10000, fee_bps=10, slip_bps=5):
    # t日終値で決定、t+1日始値で執行。全額投資・端数株可。
    cash=float(capital); shares=0.; out=[]; f=fee_bps/10000; s=slip_bps/10000
    for i,(day,r) in enumerate(a.iterrows()):
        action='なし'; fill=np.nan
        if i:
            target=signals.target.iloc[i-1]
            if target and shares==0:
                fill=r.Open*(1+s); shares=cash/(fill*(1+f)); cash=0.; action='仮想買い'
            elif not target and shares>0:
                fill=r.Open*(1-s); cash=shares*fill*(1-f); shares=0.; action='仮想売り'
        out.append((action,fill,cash+shares*r.Close,shares,cash))
    z=pd.DataFrame(out,index=a.index,columns=['execution','fill','equity','shares','cash'])
    z['drawdown_pct']=100*(z.equity/z.equity.cummax()-1)
    # 全期間の単純な買い持ち比較。同じ開始資金、初日始値で購入、終値評価。
    z['buy_hold']=capital/(a.Open.iloc[0]*(1+s)*(1+f))*a.Close
    return z

def execution_demo(qty=1200, participation=.10, scenario='通常'):
    """合成12区間。VWAP配分は事前に仮定した出来高比。POVは直前区間を参照。"""
    if qty<=0 or not 0<participation<=1: raise ValueError('注文条件が不正')
    forecast=np.array([15,11,8,6,5,5,5,5,6,8,11,15],dtype=float); forecast/=forecast.sum()
    vol=np.array([2200,1600,1000,800,650,700,850,950,1100,1400,1800,2600],dtype=float)
    p=np.array([100,100.3,100.1,100.6,100.2,100.4,100.8,101.0,100.7,101.2,101.1,101.4])
    if scenario=='後半に急落': p[6:]-=np.linspace(.3,4,6); vol[6:]*=1.7
    elif scenario=='後半に急騰': p[6:]+=np.linspace(.3,4,6); vol[6:]*=1.7
    def allocate(weights):
        # 累積丸めにより整数株で総数一致
        cum=np.floor(qty*np.cumsum(weights)+1e-9).astype(int); cum[-1]=qty
        return np.diff(np.r_[0,cum])
    tw=allocate(np.ones(12)/12); vw=allocate(forecast)
    pov=[]; rem=qty
    for i in range(12):
        # 最初の区間は観測値がないので見送る。将来出来高は参照しない。
        n=min(rem,int(vol[i-1]*participation)) if i else 0
        pov.append(n); rem-=n
    d=pd.DataFrame({'区間':np.arange(1,13),'価格':p,'市場出来高':vol,'事前出来高比':forecast,'TWAP':tw,'VWAP型':vw,'POV型':pov})
    d['累積VWAP近似']=(d['価格']*d['市場出来高']).cumsum()/d['市場出来高'].cumsum()
    summary=[]
    for k in ['TWAP','VWAP型','POV型']:
        n=int(d[k].sum()); avg=(d[k]*p).sum()/n if n else np.nan
        summary.append({'方式':k,'仮想執行株数':n,'未執行株数':qty-n,'平均価格':avg,'市場VWAPとの差(%)':100*(avg/d['累積VWAP近似'].iloc[-1]-1) if n else np.nan,'最大区間出来高比(%)':100*(d[k]/vol).max()})
    return d,pd.DataFrame(summary)
