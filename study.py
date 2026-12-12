"""観察と将来成績を分離した教育用イベント研究。売買判定は変更しない。"""
import numpy as np
import pandas as pd
from engine import RULES, decisions, backtest

THEMES={
 'CMFゼロ上抜け': ('CMFが前日0以下、当日0超。',1),
 '株価上昇・CMF低下': ('5営業日前より株価上昇、CMF低下。',-1),
 '上昇形の押し目': ('短期線>長期線、終値は長期線以上、5日前より株価下落、RVOL<1。',1),
 '高値突破・出来高増': ('終値が直前N日高値超、相対出来高が設定値以上。',1),
 'CMF・OBV同時悪化': ('両指標が5営業日前より低下。',-1),
}


def features(a, rvol=1.5):
    c=a.Close; m=a.CMF20; ob=a.OBV20
    # 現週は金曜であっても除外。休日カレンダーに依存しない保守的近似。
    w=c.resample('W-FRI').last(); ma=w.rolling(30,min_periods=30).mean(); slope=ma.pct_change(fill_method=None)
    stage=pd.Series('中間・未分類',index=w.index,dtype=object)
    stage[(w>ma)&(slope>0)]='上昇形（第2候補）'
    stage[(w<ma)&(slope<0)]='下降形（第4候補）'
    stage[ma.isna()|slope.isna()|w.isna()]='履歴不足'
    prior=a.index.to_period('W-FRI').end_time.normalize()-pd.Timedelta(days=7)
    out=pd.DataFrame(index=a.index)
    out['週足参考形状']=stage.reindex(prior).fillna('履歴不足').to_numpy()
    out['共通計算可能']=a[['MA_fast','MA_slow','prior_high','RVOL','CMF20','OBV20']].notna().all(axis=1)&m.shift(5).notna()&ob.shift(5).notna()
    out['CMFゼロ上抜け']=(m.shift(1)<=0)&(m>0)
    out['株価上昇・CMF低下']=(c>c.shift(5))&(m<m.shift(5))
    out['上昇形の押し目']=(a.MA_fast>a.MA_slow)&(c>=a.MA_slow)&(c<c.shift(5))&(a.RVOL<1)
    out['高値突破・出来高増']=(c>a.prior_high)&(a.RVOL>=rvol)
    out['CMF・OBV同時悪化']=(m<m.shift(5))&(ob<ob.shift(5))
    return out


def event_study(a, f, theme, horizon=10, threshold=2., stage='全体', split=.7):
    if theme not in THEMES or horizon not in (5,10,20) or threshold<=0: raise ValueError('研究設定が不正')
    n=len(a); cut=int(n*split); direction=THEMES[theme][1]
    # 翌日始値からH日目終値まで。未来の価格は結果列のみに使う。
    forward=100*(a.Close.shift(-horizon)/a.Open.shift(-1)-1)
    rows=[]; examples=[]
    for label,lo,hi in [('前半70%',0,cut),('後半30%',cut,n)]:
        eligible=f['共通計算可能'].to_numpy().copy()
        if stage!='全体': eligible &= (f['週足参考形状']==stage).to_numpy()
        pos=np.arange(n); eligible &= (pos>=lo)&(pos+horizon<hi)&forward.notna().to_numpy()
        selected=[]; prev=-horizon-1
        for i in np.flatnonzero(eligible&f[theme].to_numpy()):
            if i-prev>=horizon: selected.append(i); prev=i
        for name,indices in [('条件あり（重複回避）',selected),('比較：同期間の全対象日',np.flatnonzero(eligible))]:
            vals=forward.iloc[indices]; k=len(vals); wins=int((direction*vals>=threshold).sum())
            rows.append({'期間':label,'対象':name,'件数':k,'方向達成件数':wins,'方向達成率%':100*wins/k if k else np.nan,'平均騰落率%':vals.mean(),'中央値%':vals.median(),'逆方向達成率%':100*(direction*vals<=-threshold).mean() if k else np.nan})
        for i in selected:
            v=float(forward.iloc[i]); examples.append({'期間':label,'観察日':str(a.index[i].date()),'翌始値日':str(a.index[i+1].date()),'評価日':str(a.index[i+horizon].date()),'週足参考形状':f['週足参考形状'].iloc[i],'終値':a.Close.iloc[i],'CMF20':a.CMF20.iloc[i],'OBV20':a.OBV20.iloc[i],'RVOL':a.RVOL.iloc[i],'その後騰落率%':v,'結果':'方向達成' if direction*v>=threshold else ('逆方向達成' if direction*v<=-threshold else '閾値未達')})
    return pd.DataFrame(rows),pd.DataFrame(examples,columns=['期間','観察日','翌始値日','評価日','週足参考形状','終値','CMF20','OBV20','RVOL','その後騰落率%','結果'])


def fair_comparison(a, rvol, fee, slip):
    # 3方式がそろった最初の終値以降で、全方式・買い持ちを同じ翌始値から比較。
    sig={r:decisions(a,r,rvol) for r in RULES}
    ready=pd.concat([x.ready for x in sig.values()],axis=1).all(axis=1)
    starts=np.flatnonzero(ready.to_numpy()); rows=[]
    if not len(starts) or starts[0]>=len(a)-1: return pd.DataFrame(),None
    i=starts[0]; x=a.iloc[i:]; capital=10000
    for r,s in sig.items():
        b=backtest(x,s.iloc[i:],capital,fee,slip)
        eq=b.equity; rows.append({'方式':r,'損益%':100*(eq.iloc[-1]/capital-1),'最大下落%':float(b.drawdown_pct.min()),'仮想買い回数':int((b.execution=='仮想買い').sum())})
    eq=capital*x.Close.iloc[1:]/(x.Open.iloc[1]*(1+slip/10000)*(1+fee/10000)); eq=pd.concat([pd.Series([capital],index=x.index[:1]),eq]); rows.append({'方式':'同じ開始日の買い持ち','損益%':100*(eq.iloc[-1]/capital-1),'最大下落%':100*(eq/eq.cummax()-1).min(),'仮想買い回数':1})
    return pd.DataFrame(rows),x.index[1]
