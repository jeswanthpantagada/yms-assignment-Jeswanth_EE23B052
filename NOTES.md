# NOTES

## Idea

Predict **how big** today's largest move from the previous close will be, then turn that into a
probability of crossing 2%.

* Target: `log(max_move_pct)` (the size of the move, not just the yes/no label, so every row carries
  more information).
* Model: ridge regression (alpha = 30 on standardised features) with a Gaussian residual (sigma fitted
  on the training rows). `P(move > 2%) = 1 - Phi((log 2 - predicted log move) / sigma)`.
* Decision: flag the stock if `P >= 0.64`.
* Parameters live in `model.json` (22 coefficients + medians / means / scales for imputation and
  standardisation). `train_model.py` rebuilds it from the training dates only.

## Features (all from the info files the grader provides; `features.py`)

The useful trick: every info file for day *t* carries the previous trading day's close / high / low,
and `vix_asof` names that day. So the folder of past info files lets `predict.py` rebuild each stock's
daily close/high/low history, including the realised max move of earlier days, with no label file
and no look-ahead.

| Group | Features |
|---|---|
| Option-implied vol | `log(vix/sqrt(252))`, `vix_zscore_smooth`, `vix / vix_1m`, `vix / vix_3m`, `vix / vix_1y` |
| Yesterday's bar | log range `(phi-plo)/pclose`, log distance of high and low from close, `log(pvolume / mddv_20)` |
| Stock's realised history | mean range over last 5 / 20 bars, mean realised max move over last 5 / 20 days, share of last 20 days with a > 2% move |
| Market regime (same for all 50 on a day) | median implied vol, median `vix/vix_1m`, median yesterday range, median 5-day range, median 5-day max move |
| Calendar | Monday / Tuesday / Friday dummies |

The market-regime features matter most: the share of stocks that move swings from 8% to 94% between
days, and the ratio realised/implied vol drifts from ~1.5 (March) to ~0.9 (August), so a fixed
implied-vol cut-off (the template) loses precision on calm days. The largest coefficients are the
market's 5-day realised range and the stock's VIX z-score.

Blanks are imputed with training medians. Rows whose info file was masked in the training data
(the day before was a test day) are left out of training, because during grading every file is complete.

## How it was tuned (training dates only)

Nothing in `evaluator/data/` was used for training, feature selection or the threshold.

1. **Grouped CV by date.** The test dates are drawn at random from the same period, so the closest
   analogue is to hold out random whole days: 6 folds by date, repeated over 5 random fold assignments.
2. **Calm-test stress check.** The README says test days are calmer (34.4% move vs 41%). I reweighted
   the CV days (`w = exp(-lambda * day_move_rate)`) so the weighted move rate is 34.4% and checked
   precision there too.
3. **Walk-forward** (expanding window, five later blocks) as a harsher, out-of-period check.

`python train_model.py --kit <path to the kit>` prints all of this:

| threshold | CV precision | CV recall | CV score | stress precision | stress score |
|---|---|---|---|---|---|
| 0.60 | 0.681 | 0.374 | 0.752 | 0.603 | 0.694 |
| **0.64** | **0.705** | **0.312** | **0.732** | **0.627** | **0.670** |
| 0.70 | 0.741 | 0.226 | 0.687 | 0.667 | 0.619 |

0.64 was chosen as the lowest threshold whose stress-test precision keeps a clear margin above 0.60.
Lower thresholds score better in plain CV but sit too close to the pass bar on calm days.

Practice run of the official grader on the training dates: precision 0.735, recall 0.271, score 0.717.

After the model and threshold were frozen I ran the grading command once, only to confirm the
pipeline runs end to end in the sandbox (41/41 dates ran). No change was made after that run.

## What I tried that did not help

* **Gradient boosting** (sklearn HistGradientBoosting): lower AUC (0.69–0.70 vs 0.72) and worse
  calibration on held-out days. Too little data (~3,400 complete rows) for trees to beat a linear model.
* **Logistic regression** on the same features: about the same as the ridge, slightly worse score.
  Averaging the two did not help.
* **Lag features from the previous day's realised move** (`mm1`, absolute return): no gain in CV,
  and they are mostly missing in the training data (the previous day is often a test day) but present
  at grading time, so they were dropped to avoid a train/grade mismatch.
* **Smaller feature sets** (implied vol plus realised ranges only): similar CV, worse walk-forward.
* **Expiry-day flag:** only 5 training days, too noisy. The column is still in
  `user_historical_info.csv` but the model does not use it.

Walk-forward is clearly weaker (pooled precision about 0.54): a model trained on the volatile
March to June period over-predicts in the calm August. This is the main risk if the test days were
from a different period, but they are drawn from the same period, which the grouped CV reflects.

## Ideas with more time / data access

* Earnings-announcement calendar (dates are public in advance; post-results days move a lot).
* Overnight global cues (S&P 500 / Nasdaq close, GIFT Nifty at 09:00, USD/INR, crude), via
  `prepare_user_historical_info.py`. The build environment had no internet, so none were added.
* Refitting at prediction time on all past days the grader provides (labels can be rebuilt from the
  info files), to follow regime changes.

## Files

* `predict.py`: the submission entry point (falls back to an implied-vol rule if anything fails, so
  a date is never lost).
* `features.py`: feature engineering shared by training and prediction.
* `model.json`: fitted parameters.
* `train_model.py`: rebuilds `model.json` from the training dates and prints the CV tables above.
* `prepare_user_historical_info.py` → `user_historical_info.csv`: calendar columns.
* `requirements.txt`: numpy, pandas.
