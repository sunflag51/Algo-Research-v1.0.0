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
from price_data import normalize_ticker, cutoff_date, acquire
from study import THEMES, features, event_study, fair_comparison
from focus_ui import show as show_focus
from exit_ui import show_exit

st.set_page_config(page_title='アルゴリズム株取引研究 v1.3.0',layout='wide')
st.title('アルゴリズム株取引研究 v1.3.0')
st.caption('学習専用・注文送信なし。実際の投資家の注文やアルゴリズムを特定するものではありません。')

def layout(fig):
    fig.update_layout(template='plotly_white',font=dict(color='black'),paper_bgcolor='white',plot_bgcolor='white',margin=dict(l=10,r=10,t=35,b=15),legend=dict(orientation='h'),height=560,hovermode='x unified')
    return fig

@st.cache_data(ttl=1800,show_spinner=False)
def fetch(ticker,start,cutoff):
    return acquire(ticker,start,cutoff)

st.subheader('① 株価を選ぶ・分析する')
with st.form('settings'):
    mode=st.radio('データ',['実際の株価を取得','練習用（架空の株価）','日足CSVを読み込む'])
    ticker=st.text_input('銘柄コード（米国 DIS・META、日本 7203.T など）','DIS')
    asof=st.date_input('基準日（実データ用）',datetime.now(ZoneInfo('Asia/Tokyo')).date()-timedelta(days=1))
    years=st.selectbox('取得期間（年）',[2,3,5,10],index=2)
    file=st.file_uploader('日足CSV（Date,Open,High,Low,Close,Volume）',type=['csv'])
    with st.expander('詳細設定（初めは変更不要）'):
        fast=st.number_input('短期平均線',5,25,10); slow=st.number_input('長期平均線',26,60,30)
        window=st.number_input('高値・安値／平均期間',10,60,20)
        rv=st.number_input('高値突破時の出来高倍率',1.,5.,1.5,.1)
        fee=st.number_input('片道手数料 bp（10bp=0.1%）',0,100,10)
        slip=st.number_input('片道スリッページ bp',0,100,5)
    submit=st.form_submit_button('分析する',type='primary',use_container_width=True)
if not submit and 'lab' not in st.session_state:
    st.info('銘柄と基準日を選び「分析する」を押してください。練習データは明示的に選択した場合だけ使います。')
    st.stop()
if submit:
    try:
        diagnostic={}
        if mode.startswith('練習'):
            d=clean_daily(demo_daily()); label='架空の練習データ'
        elif mode.startswith('実際'):
            t=normalize_ticker(ticker)
            end=cutoff_date(t,asof)
            with st.spinner('日足を取得中'):
                d,diagnostic=fetch(t,end-timedelta(days=365*years+2),end)
            label=f'{t} / Yahoo Finance 調整日足・独立照合なし / 指定日 {asof}・取得上限 {end}・実際の最終足 {d.index[-1].date()}'
        else:
            if file is None: raise ValueError('CSVを選択してください')
            raw=pd.read_csv(file); d=clean_daily(raw); d=clean_daily(d.loc[:pd.Timestamp(asof)])
            label=f'{file.name} / 提供CSV・独立照合なし / 最終足 {d.index[-1].date()}'
        a=indicators(d,int(fast),int(slow),int(window))
        results={}
        for rule in RULES:
            sig=decisions(a,rule,rv); bt=backtest(a,sig,10000,fee,slip); results[rule]=pd.concat([sig,bt],axis=1)
        st.session_state.lab=(a,results,label,dict(fast=fast,slow=slow,window=window,rvol=rv,fee_bps=fee,slip_bps=slip,years=years),diagnostic)
    except Exception as exc:
        st.session_state.pop('lab',None); st.error(f'分析不可：{exc}'); st.stop()
a,results,label,settings,diagnostic=st.session_state.lab
st.info(label)
if diagnostic:
    st.write("取得診断",diagnostic["method"],f"{len(a)}本")
    if not diagnostic["repair"]: st.warning("価格修復なしで取得。分割等は別途確認してください。")
    if diagnostic["lag_days"]: st.warning(f"取得上限と最終足の差：{diagnostic['lag_days']}暦日（休日を含む。欠損営業日は未照合）")
    with st.expander("取得診断の詳細"): st.json(diagnostic)
st.caption('最終日: '+str(a.index[-1].date())+' ｜終値で条件を判定し、翌営業日の始値で仮想売買。最終日シグナルは未執行です。')
tf,t1,t2,t0,t3,tx=st.tabs(['② アルゴリズムの勉強（最初はここ）','③ 売買判断・チャート','④ 大口注文の仕組み','⑤ 指標の補助研究','⑥ 相談・保存','⑦ 売り条件比較（NEW）'])
with tf:
    focus_report,focus_summary,focus_logs,focus_equity=show_focus(a,label,settings)
with t0:
    st.header('今日の勉強：株価と内部の変化を分ける')
    f=features(a,settings['rvol']); r=a.iloc[-1]
    def number(x,fmt='.2f'):
        return format(x,fmt) if pd.notna(x) else '履歴不足'
    c1,c2,c3=st.columns(3)
    c1.metric('終値',number(r.Close),number(100*(r.Close/a.Close.iloc[-6]-1))+'%（5日）')
    c2.metric('CMF20',number(r.CMF20,'.3f'),number(r.CMF20-a.CMF20.iloc[-6],'.3f')+'（5日差）')
    c3.metric('OBV20（符号付き出来高比）',number(r.OBV20)+'%',number(r.OBV20-a.OBV20.iloc[-6])+'pt（5日差）')
    st.write('週足の参考形状：'+f['週足参考形状'].iloc[-1]+' ／ RVOL：'+number(r.RVOL)+'倍')
    st.caption('週足は現週を常に除外し、前週の終値・30週線・1週変化だけを参照。第1・第3の区別は行わず、正式なワインスタイン判定やBOX & RSとは別の参考形状です。')
    active=[k for k in THEMES if bool(f[k].iloc[-1]) and bool(f['共通計算可能'].iloc[-1])]
    st.write('**今日の観察テーマ：** '+('、'.join(active) if active else '該当なし・または履歴不足'))
    st.write('株価の動きとCMF・OBVの変化が同じ方向かを考えましょう。CMF・OBVは価格と出来高から計算する代理指標で、資金の実流入額や機関投資家の注文は特定できません。')
    st.caption('次回：短期線・長期線、CMFの変化、OBVの変化、下落日の出来高を確認。今日の条件の将来結果はまだ不明です。')
    st.line_chart(a[['CMF20']].tail(60)); st.line_chart(a[['OBV20']].tail(60))
    st.subheader('仮説を過去の株価で検証する')
    theme=st.selectbox('学習テーマ',list(THEMES),index=list(THEMES).index(active[0]) if active else 0)
    st.write(THEMES[theme][0]); direction='上昇' if THEMES[theme][1]>0 else '下落'
    h=st.selectbox('何営業日後を確認するか',[5,10,20],index=1)
    threshold=st.selectbox('方向達成の値幅（%）',[1.,2.,3.,5.],index=1)
    stage=st.selectbox('当時の週足参考形状',['全体','上昇形（第2候補）','下降形（第4候補）','中間・未分類'])
    summary,examples=event_study(a,f,theme,h,threshold,stage)
    st.write(f'観察日の翌始値から{h}本目の終値までに{threshold:g}%以上{direction}した割合。手数料なしの値動き研究（売買成績とは別）。')
    st.dataframe(summary.round(2),hide_index=True,use_container_width=True)
    st.caption('前半70%・後半30%を時系列で分け、区切りをまたぐ将来結果は除外。条件ありは観察間隔を評価日数以上に制限。比較の全対象日は重複し、条件ありも含むため独立標本ではありません。後半も繰り返し条件選択に使えば独立検証ではなくなります。')
    later=summary.iloc[2]; base=summary.iloc[3]
    if later['件数']<20 or base['件数']<20:
        st.warning('後半の件数が20未満です。率が高くても結論は保留。20件以上でも十分な証拠とは限りません。')
    else:
        st.write(f"後半：条件あり {later['方向達成率%']:.1f}% ／ 比較 {base['方向達成率%']:.1f}%。差は {later['方向達成率%']-base['方向達成率%']:+.1f}ポイント。因果関係や将来の有効性は未証明です。")
    st.subheader('成功例・失敗例を見比べる')
    for kind in ['方向達成','閾値未達','逆方向達成']:
        sub=examples[examples['結果']==kind]
        st.write(f'{kind}：{len(sub)}件（最新10件）'); st.dataframe(sub.tail(10).round(3),hide_index=True,use_container_width=True)
    if not examples.empty:
        st.write('**1件ずつ振り返る**（過去の確定した結果だけ）')
        chosen=st.selectbox('事例を選ぶ',list(examples.index[::-1]),format_func=lambda i: examples.loc[i,'観察日']+'｜'+examples.loc[i,'結果'])
        case=examples.loc[chosen]; i=a.index.get_loc(pd.Timestamp(case['観察日'])); v=a.iloc[max(0,i-10):i+h+1]
        fig=make_subplots(rows=3,cols=1,shared_xaxes=True,row_heights=[.5,.25,.25],vertical_spacing=.04)
        for col,label2,row2 in [('Close','終値',1),('CMF20','CMF20',2),('OBV20','OBV20（符号付き出来高比）',3)]:
            fig.add_scatter(x=v.index,y=v[col],name=label2,row=row2,col=1)
            fig.add_trace(go.Scatter(x=[a.index[i]],y=[a[col].iloc[i]],mode='markers',name='観察日',showlegend=(row2==1),marker=dict(color='#d62728',size=10)),row=row2,col=1)
        st.plotly_chart(layout(fig),use_container_width=True)
        st.write(f"観察日 {case['観察日']} → 評価日 {case['評価日']}：{case['その後騰落率%']:+.2f}%（{case['結果']}）")
        st.caption('赤い点が観察日。右側はその時点で未知だった結果です。観察日より前に何が変わったか、成功例と失敗例を見比べましょう。')
    st.subheader('同じ開始日で3方式と買い持ちを比較')
    fair,begin=fair_comparison(a,settings['rvol'],settings['fee_bps'],settings['slip_bps'])
    if begin is not None:
        st.write('共通の仮想執行開始日：'+str(begin.date())); st.dataframe(fair.round(2),hide_index=True,use_container_width=True)
        st.caption('既存ルールの目標保有状態を引き継ぎ、共通開始日の始値から全方式を資金10,000で評価。片道費用込み。未決済は終値時価。過去の全期間比較であり将来の優位性は未証明。')
    study_report=('【学習相談 v1.3.0】\n'+label+'\n設定 '+str(settings)+'\n取得診断 '+str(diagnostic)+'\n今日の観察 '+str(active)+'\nテーマ '+theme+f' / {h}営業日 / {threshold}% / {stage}\n'+summary.round(3).to_csv(index=False)+'\n成功・失敗例（各最大5件）\n'+examples.groupby('結果',sort=False).tail(5).round(3).to_csv(index=False)+'\n同じ開始日の成績\n'+fair.round(3).to_csv(index=False)+'\n研究用・将来の判断ではない')
    summary_study=summary.copy()
    st.write('相談用コピー（コード欄右上）'); st.code(study_report,language=None)
    st.download_button('学習相談テキスト保存',study_report,file_name='study_consult.txt')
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
    report='【アルゴリズム研究 v1.3.0】\n'+label+'\n設定 '+str(settings)+'\n取得診断 '+str(diagnostic)+'\n'
    for k,b in results.items():
        report+='\n'+k+'\n'+pd.concat([a[['Close','RVOL','CMF20','OBV20']],b[['signal','reason','execution','equity']]],axis=1).tail(5).round(4).to_csv()
    report+='\n【合成注文実験】'+sc+'\n'+es.round(4).to_csv(index=False)+'\n実際の取引主体は特定不可。研究用。'
    st.code(report,language=None)
    buf=BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as f:
        f.writestr('アルゴリズム中心相談.txt',focus_report)
        f.writestr('共通比較_成績.csv',focus_summary.to_csv(index=False).encode('utf-8-sig'))
        f.writestr('共通比較_資産曲線.csv',focus_equity.to_csv().encode('utf-8-sig'))
        for k,t in focus_logs.items():
            f.writestr('共通比較_売買履歴_'+k.replace('/','_').replace('／','_')+'.csv',t.to_csv(index=False).encode('utf-8-sig'))
        f.writestr('学習相談.txt',study_report); f.writestr('学習集計.csv',summary_study.to_csv(index=False).encode('utf-8-sig')); f.writestr('学習事例.csv',examples.to_csv(index=False).encode('utf-8-sig')); f.writestr('相談.txt',report); f.writestr('日足.csv',a.to_csv().encode('utf-8-sig'))
        for k,b in results.items(): f.writestr(k+'.csv',b.to_csv().encode('utf-8-sig'))
        f.writestr('合成注文履歴.csv',ed.to_csv(index=False).encode('utf-8-sig')); f.writestr('合成注文比較.csv',es.to_csv(index=False).encode('utf-8-sig'))
    st.download_button('全結果ZIP保存',buf.getvalue(),file_name='algo_lab_results_v1.3.0.zip',mime='application/zip',use_container_width=True)

with tx:
    show_exit(a,label,diagnostic,fetch,asof)
