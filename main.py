from datetime import date, timedelta, datetime
from zoneinfo import ZoneInfo
from io import BytesIO
import zipfile
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from engine import *
from price_data import normalize_ticker, date_range, fetch_daily, PriceFetchError

st.set_page_config(page_title='アルゴリズム株取引研究 v1.0.2',layout='wide')
st.title('アルゴリズム株取引研究 v1.0.2')
st.caption('学習専用・注文送信なし。実際の投資家の注文やアルゴリズムを特定するものではありません。')

def layout(fig):
    fig.update_layout(template='plotly_white',font=dict(color='black'),paper_bgcolor='white',plot_bgcolor='white',margin=dict(l=10,r=10,t=35,b=15),legend=dict(orientation='h'),height=560,hovermode='x unified')
    return fig

st.subheader('① 株価を選ぶ・分析する')
with st.form('settings'):
    mode=st.radio('データ',['実際の株価を取得','日足CSVを読み込む','練習用（架空の株価）'])
    ticker=st.text_input('銘柄コード（米国 DIS・META、日本 7203.T など）','DIS')
    asof=st.date_input('基準日（実データ用）',datetime.now(ZoneInfo('Asia/Tokyo')).date()-timedelta(days=1))
    file=st.file_uploader('日足CSV（Date,Open,High,Low,Close,Volume）',type=['csv'])
    with st.expander('詳細設定（初めは変更不要）'):
        fast=st.number_input('短期平均線',5,25,10); slow=st.number_input('長期平均線',26,60,30)
        window=st.number_input('高値・安値／平均期間',10,60,20)
        rv=st.number_input('高値突破時の出来高倍率',1.,5.,1.5,.1)
        fee=st.number_input('片道手数料 bp（10bp=0.1%）',0,100,10)
        slip=st.number_input('片道スリッページ bp',0,100,5)
    submit=st.form_submit_button('分析する',type='primary',use_container_width=True)
st.caption('実データは「分析する」を押して取得。失敗時に架空データへ自動切替しません。')
if submit:
    try:
        diagnostics=None
        if mode.startswith('練習'):
            d=clean_daily(demo_daily()); label='架空の練習データ'
        elif mode.startswith('実際'):
            t=normalize_ticker(ticker)
            start,end=date_range(t,asof)
            with st.spinner('確定日足を取得・検査中'):
                d,diagnostics=fetch_daily(t,start,end)
            label=f'{t} / Yahoo Finance 調整日足・独立照合なし / 指定日 {asof}・取得上限 {end}・実際の最終足 {d.index[-1].date()}'
        else:
            if file is None: raise ValueError('CSVを選択してください')
            raw=pd.read_csv(file); d=clean_daily(raw); d=clean_daily(d.loc[:pd.Timestamp(asof)])
            label=f'{file.name} / 提供CSV・独立照合なし / 最終足 {d.index[-1].date()}'
        a=indicators(d,int(fast),int(slow),int(window))
        results={}
        for rule in RULES:
            sig=decisions(a,rule,rv); bt=backtest(a,sig,10000,fee,slip); results[rule]=pd.concat([sig,bt],axis=1)
        st.session_state.lab102=(a,results,label,dict(fast=fast,slow=slow,window=window,rvol=rv,fee_bps=fee,slip_bps=slip),diagnostics)
    except Exception as exc:
        st.session_state.pop('lab102',None)
        st.error(f'分析不可：{exc}')
        if isinstance(exc,PriceFetchError) and exc.attempts:
            st.write('**取得診断（コピーして相談できます）**')
            st.code('\n'.join(exc.attempts),language=None)
        st.caption('再取得は「分析する」を押してください。取得制限時は連続実行を避けてください。CSVの場合も確定日足61本以上が必要です。')
        st.stop()
if 'lab102' not in st.session_state:
    st.info('銘柄コードと基準日を指定して「分析する」を押してください。')
    st.stop()
a,results,label,settings,diagnostics=st.session_state.lab102
st.info(label)
if diagnostics:
    st.success(f"実際の株価を取得：{len(a)}本 ｜ {diagnostics['method']}")
    if not diagnostics['repair']:
        st.warning('修復なしの取得経路を使用。分割等のデータ品質を別途確認してください。')
        if any('依存ライブラリ不足' in attempt for attempt in diagnostics['attempts']):
            st.error('価格修復用ライブラリが不足しています。GitHubのrequirements.txtをv1.0.2に更新し、Streamlitを再起動してください。')
    if diagnostics['lag_days'] > 4:
        st.warning(f"取得上限より最終日足が{diagnostics['lag_days']}暦日前です。休場・取引停止・取得漏れ等を確認してください。最新とは断定できません。")
    with st.expander('株価取得の詳細・診断'):
        st.write(f"yfinance: {diagnostics['version']} ｜ 期間: {diagnostics['start']} ～ {diagnostics['cutoff']}")
        st.code('\n'.join(diagnostics['attempts']),language=None)
st.caption('最終日: '+str(a.index[-1].date())+' ｜終値で条件を判定し、翌営業日の始値で仮想売買。最終日シグナルは未執行です。')
t1,t2,t3=st.tabs(['② 売買判断を見る','③ 大口注文の仕組み','④ 相談・保存'])
with t1:
    rule=st.selectbox('研究するアルゴリズム',RULES)
    desc={RULES[0]:'短期線・長期線・終値で上昇を判定。短期線が長期線以下、または終値が長期線より下で退出。',RULES[1]:'直前N日高値を終値で超え、出来高比も基準以上なら買い条件。直前N日安値を割ると売り条件。ダーバスの固定BOXとは別方式。',RULES[2]:'平均−2標準偏差を下回ると買い条件、平均以上で売り条件。下落継続に弱い。'}
    st.write(desc[rule]); z=results[rule]; n=st.slider('表示する営業日数',30,min(180,len(a)),min(100,len(a)))
    view=a.tail(n); zz=z.reindex(view.index)
    day=st.selectbox('理由を調べる日',list(view.index[::-1]),format_func=lambda x:str(x.date()))
    r=a.loc[day]; sr=z.loc[day]
    c1,c2,c3=st.columns(3); c1.metric('終値',f'{r.Close:,.2f}'); c2.metric('判定',sr.signal); c3.metric('相対出来高',f'{r.RVOL:.2f}倍' if pd.notna(r.RVOL) else '不明')
    st.write('**判定理由：** '+sr.reason)
    st.caption(f'当日のCMF20 {r.CMF20:.3f} ／ OBV20（符号付き出来高比） {r.OBV20:.2f}%：補助情報であり売買条件ではありません。')
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=[.78,.22],vertical_spacing=.05)
    fig.add_trace(go.Candlestick(x=view.index,open=view.Open,high=view.High,low=view.Low,close=view.Close,name='株価',increasing_line_color='#d62728',decreasing_line_color='#15803d'),row=1,col=1)
    lines={RULES[0]:[('MA_fast','短期線'),('MA_slow','長期線')],RULES[1]:[('prior_high','直前高値'),('prior_low','直前安値')],RULES[2]:[('mean','平均'),('band_low','平均−2σ'),('band_high','平均＋2σ')]}[rule]
    for (k,title),color in zip(lines,['#2563eb','#9333ea','#64748b']): fig.add_trace(go.Scatter(x=view.index,y=view[k],name=title,line=dict(color=color)),row=1,col=1)
    for signal,color,symbol in [('買い条件','#dc2626','triangle-up'),('売り条件','#15803d','triangle-down')]:
        ix=zz.index[zz.signal==signal]; fig.add_trace(go.Scatter(x=ix,y=view.loc[ix,'Close'],mode='markers',name=signal+'（終値判定）',marker=dict(color=color,symbol=symbol,size=11)),row=1,col=1)
    for action,symbol in [('仮想買い','circle'),('仮想売り','x')]:
        ix=zz.index[zz.execution==action]; fig.add_trace(go.Scatter(x=ix,y=zz.loc[ix,'fill'],mode='markers',name=action+'（翌始値）',marker=dict(color='#111827',symbol=symbol,size=8)),row=1,col=1)
    fig.add_trace(go.Bar(x=view.index,y=view.Volume,name='出来高',marker_color=np.where(view.Close>=view.Open,'#d62728','#15803d')),row=2,col=1)
    fig.update_xaxes(rangeslider_visible=False,type='category',nticks=8); st.plotly_chart(layout(fig),use_container_width=True)
    st.subheader('3方式の過去の仮想成績')
    summary=[]; ef=go.Figure()
    for k,b in results.items():
        summary.append({'方式':k,'期間損益%':100*(b.equity.iloc[-1]/10000-1),'最大下落%':b.drawdown_pct.min(),'仮想買い回数':int((b.execution=='仮想買い').sum()),'仮想売り回数':int((b.execution=='仮想売り').sum())})
        ef.add_scatter(x=b.index,y=b.equity,name=k)
    ef.add_scatter(x=z.index,y=z.buy_hold,name='初日から買い持ち',line=dict(dash='dash'))
    st.dataframe(pd.DataFrame(summary).round(2),hide_index=True,use_container_width=True); st.plotly_chart(layout(ef),use_container_width=True)
    st.caption('開始資金10,000（株価と同じ通貨）、全額投資・端数株可、税・配当現金・市場インパクトなし。最終評価は終値時価（未決済分の売却費用なし）。買い持ちは初日始値から、各方式は計算期間後から。過去成績は将来を保証しません。')
    with st.expander('日別の判断を詳しく見る'):
        st.dataframe(pd.concat([a[['Close','RVOL','CMF20','OBV20']],z[['signal','reason','execution','fill']]],axis=1).tail(n).round(3),use_container_width=True)
with t2:
    st.write('同じ株数を買うとしても、注文の分け方によって平均価格は変わります。ここは架空の12区間で学ぶ実験です。')
    qty=st.number_input('仮想注文株数',min_value=12,max_value=5000,value=1200,step=12)
    pct=st.slider('POV型の目安参加率（%）',1,30,10)
    sc=st.radio('値動きのシナリオ',['通常','後半に急落','後半に急騰'])
    ed,es=execution_demo(int(qty),pct/100,sc)
    st.caption('TWAP：均等配分。VWAP型：事前に仮定した出来高の分布に配分。POV型：直前区間の出来高×参加率を次の区間に注文。')
    f=make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=[.5,.5])
    f.add_scatter(x=ed['区間'],y=ed['価格'],name='仮想価格',row=1,col=1); f.add_scatter(x=ed['区間'],y=ed['累積VWAP近似'],name='累積VWAP近似',row=1,col=1)
    for k in ['TWAP','VWAP型','POV型']: f.add_bar(x=ed['区間'],y=ed[k],name=k,row=2,col=1)
    f.update_layout(barmode='group'); st.plotly_chart(layout(f),use_container_width=True)
    st.dataframe(es.round(3),hide_index=True,use_container_width=True)
    st.caption('区間の代表価格で全量約定すると仮定。板・スプレッド・注文遅延・市場への影響なし。POV型は直前区間の近似なので当区間の参加率を保証しません。未執行株は残したまま比較し、完了率が違う平均価格を単純に優劣判定しません。')
with t3:
    st.write('分析結果と理由をChatGPTに相談できます。右上のコピー、またはZIPを添付してください。')
    report='【アルゴリズム研究 v1.0.2】\n'+label+'\n設定 '+str(settings)+'\n'
    if diagnostics: report+='取得診断 '+str(diagnostics)+'\n'
    for k,b in results.items():
        report+='\n'+k+'\n'+pd.concat([a[['Close','RVOL','CMF20','OBV20']],b[['signal','reason','execution','equity']]],axis=1).tail(5).round(4).to_csv()
    report+='\n【合成注文実験】'+sc+'\n'+es.round(4).to_csv(index=False)+'\n実際の取引主体は特定不可。研究用。'
    st.code(report,language=None)
    buf=BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as f:
        f.writestr('相談.txt',report); f.writestr('日足.csv',a.to_csv().encode('utf-8-sig'))
        for k,b in results.items(): f.writestr(k+'.csv',b.to_csv().encode('utf-8-sig'))
        f.writestr('合成注文履歴.csv',ed.to_csv(index=False).encode('utf-8-sig')); f.writestr('合成注文比較.csv',es.to_csv(index=False).encode('utf-8-sig'))
    st.download_button('全結果ZIP保存',buf.getvalue(),file_name='algo_lab_results.zip',mime='application/zip',use_container_width=True)
