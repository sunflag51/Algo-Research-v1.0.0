"""Yahoo Finance 調整済日足の取得・診断。架空データへの自動切替なし。"""
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
import re
import pandas as pd
from engine import clean_daily, COLS


class PriceFetchError(ValueError):
    def __init__(self, message, attempts=()):
        super().__init__(message)
        self.attempts = list(attempts)


def normalize_ticker(value):
    t = str(value).strip().upper()
    if not re.fullmatch(r'[A-Z0-9^][A-Z0-9.^=\-]{0,29}', t):
        raise PriceFetchError('銘柄コードを1つ入力してください（例：SPY、DIS、7203.T）。')
    if re.fullmatch(r'[0-9]{4}[A-Z]?', t) or re.fullmatch(r'[0-9]{3}[A-Z]', t):
        t += '.T'
    return t


def date_range(ticker, asof, now=None):
    tz = ZoneInfo('Asia/Tokyo' if ticker.endswith('.T') else 'America/New_York')
    current = datetime.now(tz) if now is None else now.astimezone(tz)
    # 現地の当日足は取引終了後も除外（元版と同じ安全側の方針）。
    cutoff = min(asof, current.date() - timedelta(days=1))
    return cutoff - timedelta(days=550), cutoff


def prepare_daily(raw, ticker, start, cutoff):
    if not isinstance(raw, pd.DataFrame) or raw.empty:
        raise ValueError('株価が0件（空の応答）')
    d = raw.copy()
    if isinstance(d.columns, pd.MultiIndex):
        # 両方の列順（価格項目×銘柄、銘柄×価格項目）に対応。
        matches = [i for i in range(d.columns.nlevels)
                   if ticker in d.columns.get_level_values(i).astype(str).str.upper()]
        if len(matches) != 1:
            raise ValueError('取得データの銘柄列が一致しません')
        i = matches[0]
        labels = d.columns.get_level_values(i)
        label = next(x for x in labels if str(x).upper() == ticker)
        d = d.xs(label, axis=1, level=i)
        if isinstance(d.columns, pd.MultiIndex):
            raise ValueError('未対応の価格列形式です')
    d.columns = [str(c).strip().title() for c in d.columns]
    if d.columns.duplicated().any() or not set(COLS).issubset(d.columns):
        raise ValueError('始値・高値・安値・終値・出来高の列が不足または重複しています')
    if not isinstance(d.index, pd.DatetimeIndex):
        raise ValueError('取得データの日付形式が不正です')
    if d.index.tz is not None:
        d.index = d.index.tz_localize(None)
    d.index = d.index.normalize()
    d = d.loc[(d.index >= pd.Timestamp(start)) & (d.index <= pd.Timestamp(cutoff)), COLS]
    if d.empty:
        raise ValueError('指定期間の確定日足が0件です')
    return clean_daily(d)


def classify_error(exc):
    msg = str(exc).replace('\n', ' ')[:350]
    s = (type(exc).__name__ + ' ' + msg).lower()
    if isinstance(exc, ImportError):
        return '依存ライブラリ不足', msg
    if any(x in s for x in ['ratelimit', 'rate limit', 'too many requests', '429']):
        return '取得制限', msg
    if any(x in s for x in ['timeout', 'timed out', 'connection', 'curl', 'dns', 'ssl', 'network']):
        return '通信エラー', msg
    if any(x in s for x in ['401', '403', 'unauthorized', 'forbidden', 'crumb']):
        return 'アクセス・認証エラー', msg
    if any(x in s for x in ['delisted', 'no price data', 'no timezone', 'not found']):
        return '銘柄・期間・提供元の応答を要確認', msg
    return '取得・品質検査エラー', msg


def fetch_daily(ticker, start, cutoff, yf_module=None):
    if yf_module is None:
        try:
            import yfinance as yf_module
        except ImportError as exc:
            raise PriceFetchError('yfinanceを読み込めません。requirements.txtを確認してください。') from exc
    options = dict(start=str(start), end=str(cutoff + timedelta(days=1)),
                   interval='1d', auto_adjust=True, timeout=12, actions=False,
                   keepna=False)
    # いずれも同じ提供元・調整価格。無修復経路も品質検査を通す。
    methods = [
        ('個別取得・修復あり', True, lambda: yf_module.Ticker(ticker).history(**options, repair=True, raise_errors=True)),
        ('個別取得・修復なし', False, lambda: yf_module.Ticker(ticker).history(**options, repair=False, raise_errors=True)),
        ('一括取得・修復あり', True, lambda: yf_module.download(ticker, **options, repair=True, progress=False, threads=False)),
    ]
    attempts = []
    for name, repair, run in methods:
        try:
            d = prepare_daily(run(), ticker, start, cutoff)
            attempts.append(f'{name}：成功（{len(d)}本）')
            return d, {'method': name, 'repair': repair, 'attempts': attempts,
                       'version': str(getattr(yf_module, '__version__', '不明')),
                       'start': str(start), 'cutoff': str(cutoff),
                       'lag_days': (cutoff - d.index[-1].date()).days}
        except Exception as exc:
            kind, msg = classify_error(exc)
            attempts.append(f'{name}：{kind}（{type(exc).__name__}：{msg}）')
            if kind == '取得制限':
                raise PriceFetchError('Yahoo Financeが取得を制限しています。連続取得を避け、時間をおいて再実行するか、確定日足CSVを使用してください。', attempts) from exc
    raise PriceFetchError('実際の株価を取得・検証できませんでした。銘柄コード、基準日、通信状況、提供元の状態を確認してください。架空データには切り替えていません。', attempts)
