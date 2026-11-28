"""Feature engineering shared by predict.py and the offline training script.

Everything here is computed from the folder of <YYYYMMDD>_n50.info.csv files that the grader hands to
predict.py, i.e. only from information that was public before 09:15 on the day being predicted.

Key trick: every info file for day t carries the *previous trading day's* close / high / low
(pclose / phi / plo), and `vix_asof` names that previous trading day. So the folder of past info files
lets us rebuild a daily close/high/low history for each stock, and from it the realised "max move"
of earlier days (the very quantity we are predicting), without needing any label file.
"""
import csv
import glob
import math
import os

import numpy as np
import pandas as pd

SQRT252 = math.sqrt(252.0)
NUM_COLS = ['pclose', 'phi', 'plo', 'pvolume', 'mddv_20', 'vix', 'vix_1m', 'vix_3m', 'vix_6m', 'vix_1y',
            'vix_zscore_smooth', 'vix_zscore_raw']

FEATURES = [
    # option-implied volatility of the stock
    'iv', 'log_iv', 'z', 'z_raw', 'iv_vs_1m', 'iv_vs_3m', 'iv_vs_1y',
    # yesterday's bar
    'rng1', 'up1', 'dn1', 'ret1_abs', 'mm1', 'rng1_over_iv', 'volr',
    # realised history of the stock
    'rng5', 'rng20', 'mm5', 'mm20', 'mvfreq20', 'rng20_over_iv',
    # market-wide regime (same for all 50 stocks on a day)
    'mkt_iv', 'mkt_iv_vs_1m', 'mkt_rng1', 'mkt_mm1', 'mkt_mvfrac1', 'mkt_ret1', 'mkt_rng5', 'mkt_mm5',
    # stock relative to market
    'iv_rel', 'rng1_rel',
    # calendar
    'dow0', 'dow1', 'dow4',
]


LOG_COLS = ['rng1', 'up1', 'dn1', 'rng5', 'rng20', 'mm5', 'mm20', 'mkt_iv', 'mkt_rng1', 'mkt_rng5',
            'mkt_mm5']
# The columns the final model actually uses (chosen by grouped CV on the training dates, see NOTES.md).
MODEL_COLS = ['log_iv', 'z', 'iv_vs_1m', 'iv_vs_3m', 'iv_vs_1y', 'l_rng1', 'l_up1', 'l_dn1', 'volr', 'l_rng5',
              'l_rng20', 'l_mm5', 'l_mm20', 'mvfreq20', 'l_mkt_iv', 'mkt_iv_vs_1m', 'l_mkt_rng1', 'l_mkt_rng5',
              'l_mkt_mm5', 'dow0', 'dow1', 'dow4']


def model_matrix(f):
    """Turn build_features() output into the model's input columns (logs of the size-like features)."""
    f = f.copy()
    for c in LOG_COLS:
        f['l_' + c] = np.log(f[c].astype(float).clip(lower=0.05))
    return f[MODEL_COLS].astype(float)


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load_info_dir(hist_dir, upto=None):
    """Load every info file in hist_dir (dated <= upto if given) into one DataFrame."""
    rows = []
    for p in sorted(glob.glob(os.path.join(hist_dir, '*_n50.info.csv'))):
        d = os.path.basename(p)[:8]
        if upto is not None and d > upto:
            continue
        with open(p, newline='') as f:
            for r in csv.DictReader(f):
                rows.append(r)
    return info_frame(rows)


def info_frame(rows):
    df = pd.DataFrame(rows)
    df['date'] = df['date'].astype(str).str[:8]
    for c in NUM_COLS:
        df[c] = df[c].map(_num) if c in df else np.nan
    df['vix_asof'] = df['vix_asof'].map(lambda x: str(x).split('.')[0] if str(x) not in ('', 'nan', 'None') else None)
    return df


def daily_history(info):
    """Rebuild per-stock daily bars from the info rows.

    Row (t, name) tells us close/high/low of trading day vix_asof(t) = previous trading day of t.
    When vix_asof is blank (masked file), we can still use the row's range but not its day.
    Returns DataFrame indexed by (name, day) with close, high, low and, where the close of the day
    before is known, the realised max move % and abs return %.
    """
    h = info[info['vix_asof'].notna() & info['pclose'].notna()][['name', 'vix_asof', 'pclose', 'phi', 'plo']]
    h = h.rename(columns={'vix_asof': 'day', 'pclose': 'close', 'phi': 'high', 'plo': 'low'})
    h = h.drop_duplicates(['name', 'day']).sort_values(['name', 'day'])
    # the close of the day before `day` is known when `day` itself has an info file
    prev = info[info['pclose'].notna()][['name', 'date', 'pclose']].rename(columns={'date': 'day', 'pclose': 'pc'})
    h = h.merge(prev, on=['name', 'day'], how='left')
    h['mm'] = np.maximum(h['high'] - h['pc'], h['pc'] - h['low']) / h['pc'] * 100
    h['ret_abs'] = (h['close'] / h['pc'] - 1).abs() * 100
    h['rng'] = (h['high'] - h['low']) / h['close'] * 100
    return h


def build_features(info, dates=None):
    """Feature rows for every (date, name) in `info` (or only `dates`), using only rows dated <= date."""
    info = info.copy()
    info['iv'] = info['vix'] / SQRT252
    hist = daily_history(info)
    hist_by_name = {n: g.reset_index(drop=True) for n, g in hist.groupby('name')}

    if dates is None:
        dates = sorted(info['date'].unique())
    out = []
    for d in dates:
        today = info[info['date'] == d].copy()
        if today.empty:
            continue
        f = pd.DataFrame({'date': d, 'name': today['name'].values})
        iv = today['iv'].values
        pc, hi, lo = today['pclose'].values, today['phi'].values, today['plo'].values
        f['iv'] = iv
        f['log_iv'] = np.log(iv)
        f['z'] = today['vix_zscore_smooth'].values
        f['z_raw'] = today['vix_zscore_raw'].values
        f['iv_vs_1m'] = today['vix'].values / today['vix_1m'].values
        f['iv_vs_3m'] = today['vix'].values / today['vix_3m'].values
        f['iv_vs_1y'] = today['vix'].values / today['vix_1y'].values
        f['rng1'] = (hi - lo) / pc * 100
        f['up1'] = (hi / pc - 1) * 100
        f['dn1'] = (1 - lo / pc) * 100
        f['volr'] = np.log(today['pvolume'].values / today['mddv_20'].values)

        asof = today['vix_asof'].iloc[0] if today['vix_asof'].notna().any() else None
        mm1, ret1, rng5, rng20, mm5, mm20, freq20 = ([] for _ in range(7))
        for name in today['name'].values:
            g = hist_by_name.get(name)
            if g is None:
                past = None
            else:
                past = g[g['day'] < d]
            if past is None or past.empty:
                for lst in (mm1, ret1, rng5, rng20, mm5, mm20, freq20):
                    lst.append(np.nan)
                continue
            last = past.iloc[-1]
            is_yday = asof is not None and last['day'] == asof
            mm1.append(last['mm'] if is_yday else np.nan)
            ret1.append(last['ret_abs'] if is_yday else np.nan)
            r = past['rng'].values
            m = past['mm'].dropna().values
            rng5.append(np.nanmean(r[-5:]))
            rng20.append(np.nanmean(r[-20:]))
            mm5.append(np.mean(m[-5:]) if len(m) else np.nan)
            mm20.append(np.mean(m[-20:]) if len(m) else np.nan)
            freq20.append(np.mean(m[-20:] > 2) if len(m) >= 3 else np.nan)
        f['mm1'] = mm1
        f['ret1_abs'] = ret1
        f['rng5'] = rng5
        f['rng20'] = rng20
        f['mm5'] = mm5
        f['mm20'] = mm20
        f['mvfreq20'] = freq20
        f['rng1_over_iv'] = f['rng1'] / f['iv']
        f['rng20_over_iv'] = f['rng20'] / f['iv']

        f['mkt_iv'] = np.nanmedian(iv) if np.isfinite(iv).any() else np.nan
        f['mkt_iv_vs_1m'] = np.nanmedian(f['iv_vs_1m']) if f['iv_vs_1m'].notna().any() else np.nan
        f['mkt_rng1'] = f['rng1'].median()
        f['mkt_mm1'] = f['mm1'].median()
        f['mkt_mvfrac1'] = (f['mm1'] > 2).mean() if f['mm1'].notna().any() else np.nan
        f['mkt_ret1'] = f['ret1_abs'].median()
        f['mkt_rng5'] = f['rng5'].median()
        f['mkt_mm5'] = f['mm5'].median()
        f['iv_rel'] = f['iv'] / f['mkt_iv']
        f['rng1_rel'] = f['rng1'] / f['mkt_rng1']

        wd = pd.Timestamp(d).weekday()
        f['dow0'] = float(wd == 0)
        f['dow1'] = float(wd == 1)
        f['dow4'] = float(wd == 4)
        out.append(f)
    return pd.concat(out, ignore_index=True)
