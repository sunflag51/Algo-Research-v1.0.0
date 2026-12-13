"""最初に学ぶ画面。既存の学習画面や注文実験は別タブに維持する。"""
import pandas as pd
import streamlit as st
from focus import comparison


def show(a,label,settings):
    st.header('アルゴリズムの本質：何を根拠に買い、何を根拠に売るか')
    st.write('最初は①売買ルール、②成績とリスク、③実際の仮想売買の理由、の順番だけ見ましょう。')
    st.markdown('**トレンド追随**：上昇の流れに乗る。\n\n**高値突破**：直前の高値と出来高を確認する。\n\n**平均回帰**：平均から下に離れた株価の戻りを研究する。')
    experiment=st.radio('今回の勉強（選ぶだけで再計算・株価の再取得不要）',['基本3方式','短期線5・10・20日比較'],key='focus_experiment')
    summary,logs,eq,begin=comparison(a,settings,experiment)
    if begin is None:
        st.warning('共通比較に必要な日足が不足しています。取得期間を長くして分析してください。')
        return '',summary,logs,eq
    st.caption(f'共通の仮想購入可能日：{begin.date()} ／ 最終足：{a.index[-1].date()} ／ 初期資金10,000（現地通貨）')
    st.caption(f"今回の設定：短期{settings['fast']}日・長期{settings['slow']}日・高値等{settings['window']}日・出来高倍率{settings['rvol']}・片道手数料{settings['fee_bps']}bp・スリッページ{settings['slip_bps']}bp。")
    st.subheader('① まず見る3項目')
    st.dataframe(summary[['方式','期間損益%','最大下落%','仮想買い回数','完了取引数','未決済']].round(2),hide_index=True,use_container_width=True)
    st.caption('期間損益＝最後にどれだけ増減したか。最大下落＝途中で一番大きく減った割合。回数＝どの程度売買したか。')
    st.line_chart(eq)
    with st.expander('② もっと詳しく：勝率・PF・カルマー・シャープ'):
        st.dataframe(summary.round(3),hide_index=True,use_container_width=True)
        st.write('PF：確定利益額の合計 ÷ 確定損失額の合計（正の大きさ）。カルマー：年率複利 ÷ 最大下落の大きさ。シャープ：日次収益率の平均 ÷ 標準偏差 × √252（無リスク利回り0%の学習用）。')
        st.caption('勝率・平均損益・PFは完了取引のみ。未決済は資産曲線・最大下落・期間損益に反映。買い持ちの確定取引指標は対象外。PFは損失ゼロなら無限大（または算出不可）、最大下落ゼロならカルマー算出不可。年率複利は資産曲線の日付の暦日差を使用。')
    st.subheader('③ 1回の売買を見て、なぜそうなったかを考える')
    chosen=st.selectbox('売買理由を確認する方式',list(logs),key='focus_rule')
    t=logs[chosen]
    if t.empty:
        st.info('完了した取引はありません。勝率やPFは判断できません。')
    else:
        st.dataframe(t.tail(10).round(3),hide_index=True,use_container_width=True)
        pick=st.selectbox('調べる取引（新しい順）',list(t.index[::-1]),format_func=lambda i:f"{t.loc[i,'買い日']} → {t.loc[i,'売り日']} ｜ {t.loc[i,'損益%']:+.2f}%",key='focus_trade')
        r=t.loc[pick]
        st.write(f"買い：{r['買い日']} ／ {r['買い理由']}（判定 {r['買い判定日']}）")
        st.write(f"売り：{r['売り日']} ／ {r['売り理由']}（判定 {r['売り判定日']}）")
        st.write(f"費用込みの確定損益：{r['損益%']:+.2f}% ／ 保有 {r['保有営業日数']}営業日間隔")
    st.caption('過去の仮想取引です。終値判定→翌営業日始値執行。株価の独立照合なし。未決済の最終売却費用、税、現金金利、市場インパクトなし。CMF・OBV・週足・BOXは既存アルゴリズムの売買条件に追加していません。')
    report='【アルゴリズム中心 学習相談 v1.3.0】\n'+label+'\n設定 '+str(settings)+'\n比較 '+experiment+'\n共通開始日 '+str(begin.date())+'\n'+summary.round(4).to_csv(index=False)+'\n選択方式 '+chosen+'\n直近完了取引（最大5件）\n'+t.tail(5).round(4).to_csv(index=False)+'\n研究用。基本の売買ルールを変えず、なぜ買い・売りになったか、買い持ちとの差を初心者向けに説明。'
    st.subheader('④ 相談用コピー（ここだけ送ればOK）')
    st.code(report,language=None)
    st.download_button('アルゴリズム相談テキスト保存',report,file_name='algo_focus_consult.txt',key='focus_download')
    return report,summary,logs,eq
