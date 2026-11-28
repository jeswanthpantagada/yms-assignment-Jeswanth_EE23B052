#!/usr/bin/env python3
"""Predict, for one trading day, which Nifty-50 stocks will move more than 2% from the previous close.

  python predict.py --date YYYYMMDD --historical-info DIR --user-historical-info FILE --out-dir DIR

Uses only the info files dated <= --date in --historical-info (the grader gives nothing later) and
the fixed parameters in model.json (fitted on the training dates by train_model.py).

How it works, in one line: estimate the size of today's largest move from the previous close
(ridge regression on log scale, using option-implied vol, yesterday's bar, the stock's and the
market's recent realised moves), turn that into P(move > 2%), and flag the stock if P >= threshold.
"""
import argparse
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from features import build_features, load_info_dir, model_matrix  # noqa: E402


def prob_move(m, X):
    Xf = X[m['cols']].fillna(pd.Series(m['median'], index=m['cols']))
    A = (Xf.values - np.array(m['mean'])) / np.array(m['scale'])
    pred = m['intercept'] + A @ np.array(m['coef'])
    zs = (math.log(2.0) - pred) / m['sigma']
    return np.array([1 - 0.5 * (1 + math.erf(v / math.sqrt(2))) for v in zs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', required=True)
    ap.add_argument('--historical-info', required=True)
    ap.add_argument('--user-historical-info', default=None)  # not needed by this model (see NOTES.md)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()

    today_path = os.path.join(a.historical_info, a.date + '_n50.info.csv')
    with open(today_path, newline='') as f:
        names = [r['name'] for r in csv.DictReader(f)]

    with open(os.path.join(HERE, 'model.json')) as f:
        m = json.load(f)

    try:
        info = load_info_dir(a.historical_info, upto=a.date)
        feats = build_features(info, dates=[a.date])
        p = prob_move(m, model_matrix(feats))
        flag = dict(zip(feats['name'], p >= m['threshold']))
    except Exception as e:  # never lose a whole day: fall back to an implied-vol rule
        print('feature pipeline failed (%s); using fallback rule' % e, file=sys.stderr)
        flag = {}
        with open(today_path, newline='') as f:
            for r in csv.DictReader(f):
                try:
                    flag[r['name']] = float(r['vix']) / math.sqrt(252) > 2.2
                except (TypeError, ValueError):
                    flag[r['name']] = False

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, a.date + '.predictions.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['name', 'prediction'])
        for n in names:
            w.writerow([n, bool(flag.get(n, False))])


if __name__ == '__main__':
    main()
