#!/usr/bin/env python3
"""Offline training: fit the model on the TRAINING dates only and write model.json.

  python train_model.py                       # uses data/historical_info and data/train_labels.csv

Nothing in evaluator/data/ (test dates, test labels, info_all.csv) is read here.

Model: ridge regression of log(max_move_pct) on the features in features.MODEL_COLS, with a
Gaussian residual. P(move > 2%) = 1 - Phi((log 2 - predicted log move) / sigma). A stock is flagged
when that probability is >= THRESHOLD.

The script also prints the cross-validation numbers quoted in NOTES.md:
  * grouped 6-fold CV by date (test dates are drawn at random from the same period, so holding out
    random whole days mirrors the real split), averaged over 5 random fold assignments;
  * a "calm-test stress" version of the same CV, where days are re-weighted so the move rate is 34.4%
    (the test rate stated in the README), to check precision stays above 0.60;
  * a walk-forward (expanding window) check.
"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd

from features import build_features, load_info_dir, model_matrix, MODEL_COLS

ALPHA = 30.0        # ridge penalty (on standardised features)
THRESHOLD = 0.64    # probability cut-off, chosen below


def phi(x):
    return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def fit(X, ly, alpha=ALPHA):
    med = X.median()
    Xf = X.fillna(med)
    mu, sd = Xf.mean(), Xf.std(ddof=0).replace(0, 1)
    A = ((Xf - mu) / sd).values
    A1 = np.hstack([np.ones((len(A), 1)), A])
    pen = alpha * np.eye(A1.shape[1])
    pen[0, 0] = 0
    beta = np.linalg.solve(A1.T @ A1 + pen, A1.T @ ly)
    sigma = float(np.std(ly - A1 @ beta))
    return dict(cols=list(X.columns), median=med.tolist(), mean=mu.tolist(), scale=sd.tolist(),
                intercept=float(beta[0]), coef=beta[1:].tolist(), sigma=sigma)


def predict_prob(m, X):
    Xf = X[m['cols']].fillna(pd.Series(m['median'], index=m['cols']))
    A = (Xf.values - np.array(m['mean'])) / np.array(m['scale'])
    pred = m['intercept'] + A @ np.array(m['coef'])
    return 1 - phi((math.log(2.0) - pred) / m['sigma'])


def score(p, r):
    return 0.0 if p <= 0 or r <= 0 else math.sqrt(1 / (0.75 / p + 0.25 / r))


def pr(prob, y, t, w=None):
    w = np.ones(len(y)) if w is None else w
    f = prob >= t
    tp = (w * (f & (y == 1))).sum()
    p = tp / max((w * f).sum(), 1e-12)
    r = tp / (w * y).sum()
    return p, r, score(p, r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kit', default='.', help='folder that holds data/historical_info and data/train_labels.csv')
    ap.add_argument('--out', default='model.json')
    a = ap.parse_args()

    info = load_info_dir(os.path.join(a.kit, 'data', 'historical_info'))
    F = build_features(info)
    lab = pd.read_csv(os.path.join(a.kit, 'data', 'train_labels.csv'), dtype={'date': str})
    D = F.merge(lab, on=['date', 'name'])
    # Rows whose info file was masked (previous day is a test day) have no VIX/price columns.
    # At grading time every file is complete, so we train and validate only on complete rows.
    D = D[D['iv'].notna()].reset_index(drop=True)
    X = model_matrix(D)
    y = D['moved'].astype(str).str.lower().isin(['true', '1']).astype(int).values
    ly = np.log(D['max_move_pct'].clip(lower=0.05)).values
    print('training rows: %d  (%d dates, move rate %.3f)' % (len(D), D['date'].nunique(), y.mean()))

    # day weights for the calm-test stress check: w = exp(-lam * day_move_rate), mean rate -> 0.344
    dr = D.groupby('date')['moved'].transform(lambda s: s.astype(str).str.lower().eq('true').mean()).values
    lo, hi = 0.0, 20.0
    for _ in range(60):
        lam = (lo + hi) / 2
        w = np.exp(-lam * dr)
        lo, hi = (lam, hi) if (w * y).sum() / w.sum() > 0.344 else (lo, lam)

    dates = np.array(sorted(D['date'].unique()))
    ths = [0.55, 0.60, 0.62, 0.64, 0.66, 0.70]
    res, res_w = {t: [] for t in ths}, {t: [] for t in ths}
    for seed in range(5):
        perm = np.random.RandomState(seed).permutation(dates)
        grp = D['date'].map({d: i % 6 for i, d in enumerate(perm)}).values
        prob = np.zeros(len(D))
        for k in range(6):
            tr, te = grp != k, grp == k
            prob[te] = predict_prob(fit(X[tr], ly[tr]), X[te])
        for t in ths:
            res[t].append(pr(prob, y, t))
            res_w[t].append(pr(prob, y, t, w))
    print('\ngrouped 6-fold CV by date (mean of 5 fold assignments)        | calm-test stress (34.4% move rate)')
    for t in ths:
        p, r, s = np.mean(res[t], 0)
        pw, rw, sw = np.mean(res_w[t], 0)
        print('  threshold %.2f: precision %.3f recall %.3f score %.3f | precision %.3f recall %.3f score %.3f'
              % (t, p, r, s, pw, rw, sw))

    print('\nwalk-forward (train on all earlier dates, predict the next block)')
    blocks = np.array_split(dates[30:], 5)
    allp, ally = [], []
    for b in blocks:
        tr, te = (D['date'] < b[0]).values, D['date'].isin(b).values
        p_ = predict_prob(fit(X[tr], ly[tr]), X[te])
        allp.append(p_)
        ally.append(y[te])
        pp, rr, ss = pr(p_, y[te], THRESHOLD)
        print('  %s..%s  move rate %.3f  precision %.3f recall %.3f score %.3f'
              % (b[0], b[-1], y[te].mean(), pp, rr, ss))
    pp, rr, ss = pr(np.concatenate(allp), np.concatenate(ally), THRESHOLD)
    print('  pooled: precision %.3f recall %.3f score %.3f' % (pp, rr, ss))

    m = fit(X, ly)
    m['threshold'] = THRESHOLD
    m['note'] = 'ridge on log(max_move_pct), trained on training dates only; see NOTES.md'
    pin = predict_prob(m, X)
    p, r, s = pr(pin, y, THRESHOLD)
    print('\nfinal model, in-sample on training rows: precision %.3f recall %.3f score %.3f' % (p, r, s))
    print('coefficients (standardised):')
    for c, b in sorted(zip(m['cols'], m['coef']), key=lambda z: -abs(z[1])):
        print('  %-14s %+.4f' % (c, b))
    with open(a.out, 'w') as f:
        json.dump(m, f, indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
