"""売り条件比較の独立タブ。ネット取得は明示操作時のみ。"""
from datetime import date,timedelta
from io import BytesIO
import zipfile,json
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from exit_lab import CONFIG,TICKERS,METHODS,BASE,HOLD,exit_comparison
from price_data import cutoff_date

@st.cache_data(show_spinner=False,max_entries=32)
def compute(d):
    return exit_comparison(d)

def show_exit(a,label,diagnostic,fetch,asof):
    st.header('第2段階：買い方は同じ、売り方だけ変える')
    st.write('20日高値を終値で突破し、出来高が直前20日平均の1.5倍以上なら買い。売り方だけを5通り比較します。')
    st.dataframe(pd.DataFrame([{'方式':k,'売り条件（終値）':v} for k,v in METHODS.items()]),hide_index=True,use_container_width=True)
    st.caption('現在の1銘柄では取得済みの日足の全期間を使用します。一括取得時は約5年間です。')
    st.caption('固定設定：10日・30日線、20日高値、RVOL1.5倍、片道手数料10bp・スリッページ5bp、初期資金10,000。Eは約定価格から5%下落を終値で判定し翌始値で売るため、損失5%以内を保証しません。')
    st.caption('全方式で開始時の保有目標を旧版の高値突破型から引き継ぎます。買いの判定式は同一ですが、売却後の再購入の機会は方式ごとに異なります。')
    source=st.radio('研究対象',['現在の1銘柄（取得済み）','9銘柄一括（実データ）'],key='exit_source')
    if source.startswith('現在'):
        try:
            pack={label.split(' / ')[0]:(compute(a),label,diagnostic)}; errors={}
        except Exception as exc:
            st.warning(f'売り条件比較不可：{exc}'); return
    else:
        st.caption('指定日から約5年間の取得。取得失敗は除外し、架空データで補いません。')
        with st.form('exit_batch_form'):
            chosen=st.multiselect('比較銘柄',TICKERS,default=TICKERS)
            end_date=st.date_input('一括研究の基準日',value=asof,key='exit_date')
            go_batch=st.form_submit_button('選択銘柄を一括分析',type='primary')
        if go_batch:
            pack={}; errors={}; bar=st.progress(0); status=st.empty()
            for i,t in enumerate(chosen):
                status.write(f'{t} を取得・計算中（{i+1}/{len(chosen)}）')
                try:
                    cutoff=cutoff_date(t,end_date); d,diag=fetch(t,cutoff-timedelta(days=365*5+2),cutoff)
                    lab=f'{t} / Yahoo Finance 調整日足・独立照合なし / 指定日 {end_date}・取得上限 {cutoff}・実際の最終足 {d.index[-1].date()}'
                    pack[t]=(compute(d),lab,diag)
                except Exception as exc: errors[t]=str(exc)
                bar.progress((i+1)/len(chosen))
            status.empty(); bar.empty()
            st.session_state.exit_batch=(pack,errors,tuple(chosen),end_date)
        if 'exit_batch' not in st.session_state:
            st.info('一括分析ボタンを押してください。'); return
        pack,errors,ran,ran_date=st.session_state.exit_batch
        st.caption(f'実行済みの条件：{ran_date} / {", ".join(ran)} / 成功 {len(pack)}/{len(ran)}')
        if tuple(chosen)!=ran or end_date!=ran_date: st.warning('表示は前回実行結果です。変更後は一括分析を押してください。')
    if errors:
        st.warning('取得・計算失敗（成績比較から除外）：'+'、'.join(errors))
        with st.expander('失敗理由'): st.json(errors)
    if not pack: return
    rows=[]; dates=[]
    for t,(res,lab,diag) in pack.items():
        s,logs,eq,daily,begin=res
        rows.append(s.assign(銘柄=t,共通開始日=str(begin.date()),最終足=str(eq.index[-1].date())))
        dates.append((str(begin.date()),str(eq.index[-1].date())))
    all_s=pd.concat(rows,ignore_index=True)
    if len(set(dates))>1: st.warning('銘柄間で開始日または最終足が異なります。銘柄横断の単純な成績順位は比較しないでください。')
    st.subheader('① 全銘柄の比較（期間損益%）')
    st.dataframe(all_s.pivot(index='銘柄',columns='方式',values='期間損益%').reindex(index=list(pack),columns=[*METHODS,HOLD]).round(2),use_container_width=True)
    ticker=st.selectbox('詳しく勉強する銘柄',list(pack),key='exit_ticker')
    (s,logs,eq,daily,begin),lab,diag=pack[ticker]
    st.write(lab); st.caption(f'共通開始日 {begin.date()} ／ 最終足 {eq.index[-1].date()} ／ 価格独立照合なし')
    if diag: st.caption(f"取得：{diag.get('method')} ／ 修復 {diag.get('repair')} ／ 上限との差 {diag.get('lag_days')}暦日")
    st.subheader('② 基本型との違い')
    st.dataframe(s[['方式','期間損益%','最大下落%','基本型との差・損益pt','基本型との差・最大下落pt','完了取引数','未決済']].round(2),hide_index=True,use_container_width=True)
    st.caption('差がプラスなら利益率が高い、または最大下落が浅い。未決済の時価評価込み。')
    st.line_chart(eq)
    with st.expander('詳しい成績（PF・勝率など）'): st.dataframe(s.round(3),hide_index=True,use_container_width=True)
    st.subheader('③ 同じ日に買った取引を比べる')
    entries=sorted({str(dt.date()) for z in daily.values() for dt in z.index[z.execution=='仮想買い']},reverse=True)
    selected=[]
    if entries:
        entry=st.selectbox('購入日',entries,key='exit_entry')
        for k,z in daily.items():
            day=pd.Timestamp(entry); t=logs[k]; hit=t[t['買い日']==entry]
            if len(hit): selected.append({'方式':k,**hit.iloc[0].to_dict(),'状態':'完了'})
            elif day in z.index and z.loc[day,'execution']=='仮想買い': selected.append({'方式':k,'買い日':entry,'買い価格':float(z.loc[day,'fill']),'状態':'未決済'})
            else: selected.append({'方式':k,'状態':'この日に購入なし'})
        matched=pd.DataFrame(selected)
        st.dataframe(matched.round(3),hide_index=True,use_container_width=True)
        st.caption('購入がない方式は既に保有中、または待機中の場合があります。同日購入があれば出口の違いを直接比較できます。')
        all_exit=[pd.Timestamp(r['売り日']) for r in selected if r.get('売り日')]
        if any(r['状態']=='未決済' for r in selected): all_exit.append(eq.index[-1])
        end=max(all_exit+[pd.Timestamp(entry)])
        z=daily[BASE]; v=z.loc[pd.Timestamp(entry)-pd.Timedelta(days=35):end+pd.Timedelta(days=7)]
        fig=go.Figure(); fig.add_scatter(x=v.index,y=v.Close,name='終値',line=dict(color='#111827'))
        for k,c in [('prior_low','20日安値'),('low10','10日安値'),('low30','30日安値'),('MA_slow','30日平均')]: fig.add_scatter(x=v.index,y=v[k],name=c,line=dict(dash='dot'))
        for r in selected:
            if r.get('買い価格') is not None:
                fig.add_scatter(x=[pd.Timestamp(entry)],y=[r['買い価格']],mode='markers',name=r['方式']+' 買い',marker=dict(symbol='triangle-up',size=10,color='#dc2626'),showlegend=False)
            if r.get('売り日'):
                fig.add_scatter(x=[pd.Timestamp(r['売り日'])],y=[r['売り価格']],mode='markers',name=r['方式']+' 売り',marker=dict(symbol='triangle-down',size=12))
            if r['方式'].startswith('E') and r.get('買い価格') is not None:
                fig.add_scatter(x=[pd.Timestamp(entry),pd.Timestamp(r['売り日']) if r.get('売り日') else end],y=[r['買い価格']*.95]*2,name='E 5%判定線',line=dict(dash='dash',color='#dc2626'))
        fig.update_layout(template='plotly_white',height=500,legend=dict(orientation='h'),hovermode='x unified'); st.plotly_chart(fig,use_container_width=True)
    else: matched=pd.DataFrame(); st.info('購入なし')
    method=st.selectbox('全取引を見る方式',list(METHODS),key='exit_method')
    st.dataframe(logs[method].round(3),hide_index=True,use_container_width=True)
    st.caption('終値判定→翌営業日の始値で執行。売却が早いほど利益を取り逃す場合もあります。少数取引・同期間の探索であり将来の優位性は未証明です。')
    report='【売り条件比較 学習相談 v1.3.0】\n固定設定（取得期間はデータによる。一括取得時のみ5年） '+str({k:v for k,v in CONFIG.items() if k!='years'})+'\n比較結果（取得失敗 '+str(list(errors))+'）\n'+all_s[['銘柄','方式','共通開始日','最終足','期間損益%','最大下落%','完了取引数','未決済','カルマー','PF（確定金額）']].round(3).to_csv(index=False)+'\n詳細 '+lab+'\n同日購入比較\n'+matched.round(3).to_csv(index=False)+'\n選択方式 '+method+'\n全完了取引\n'+logs[method].round(4).to_csv(index=False)+'\n研究用。買い条件固定、売り条件の違いを初心者向けに説明。'
    st.subheader('④ 学習相談用コピー（コード右上）'); st.code(report,language=None)
    st.download_button('売り条件相談テキスト保存',report,'exit_consult.txt',key='exit_txt')
    buf=BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as f:
        f.writestr('売り条件相談.txt',report); f.writestr('全銘柄比較.csv',all_s.to_csv(index=False).encode('utf-8-sig'))
        f.writestr('取得診断.json',json.dumps({'errors':errors,'data':{t:{'label':v[1],'diagnostic':v[2]} for t,v in pack.items()}},ensure_ascii=False,default=str,indent=2))
        for i,(t,((s,logs,eq,daily,begin),lab,diag)) in enumerate(pack.items()):
            prefix=f'{i+1}_{t.replace("/","_").replace(chr(92),"_")}/'
            f.writestr(prefix+'資産曲線.csv',eq.to_csv().encode('utf-8-sig'))
            for k,z in daily.items():
                f.writestr(prefix+k+'_日別.csv',z.to_csv().encode('utf-8-sig')); f.writestr(prefix+k+'_売買履歴.csv',logs[k].to_csv(index=False).encode('utf-8-sig'))
    st.download_button('売り条件研究 結果ZIP保存',buf.getvalue(),'exit_research_v1.3.0_results.zip',mime='application/zip',key='exit_zip')
