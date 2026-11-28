#!/usr/bin/env python3
"""Build user_historical_info.csv (required by the grader).

  python prepare_user_historical_info.py --dates data/all_dates.txt --names data/n50_names.txt \
                                         --out user_historical_info.csv

The model in predict.py gets everything it needs from the info files themselves (it rebuilds each
stock's daily close/high/low history from them), so this file only carries calendar columns that are
known years in advance and therefore cannot leak anything:

  weekday              0 = Monday .. 4 = Friday
  is_monthly_expiry    1 on the last Tuesday of the month (NSE monthly F&O expiry), else 0
  days_to_expiry       calendar days until that month's last Tuesday (0 on expiry day)
  day_of_month         1..31

No external market data was added (see NOTES.md for what was tried / considered).
"""
import argparse
import calendar
import csv
import datetime


def last_tuesday(y, m):
    last = calendar.monthrange(y, m)[1]
    d = datetime.date(y, m, last)
    while d.weekday() != 1:
        d -= datetime.timedelta(days=1)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dates', default='data/all_dates.txt')
    ap.add_argument('--names', default='data/n50_names.txt')
    ap.add_argument('--out', default='user_historical_info.csv')
    a = ap.parse_args()
    dates = open(a.dates).read().split()
    names = open(a.names).read().split()

    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['date', 'name', 'weekday', 'is_monthly_expiry', 'days_to_expiry', 'day_of_month'])
        for d in dates:
            day = datetime.datetime.strptime(d, '%Y%m%d').date()
            exp = last_tuesday(day.year, day.month)
            if exp < day:  # past this month's expiry: count to next month's
                nm = (day.replace(day=1) + datetime.timedelta(days=32))
                exp = last_tuesday(nm.year, nm.month)
            for n in names:
                w.writerow([d, n, day.weekday(), int(exp == day), (exp - day).days, day.day])
    print('wrote %s: %d dates x %d names' % (a.out, len(dates), len(names)))


if __name__ == '__main__':
    main()
