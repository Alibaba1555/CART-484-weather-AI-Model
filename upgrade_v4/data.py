"""Dense hourly data grid, labels and vectorised features for the v4 experiments.

Everything here is training-side (NumPy). The Pi runtime re-implements the
features in pure Python; tests check that both give the same numbers.
"""
import csv
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOUR = timedelta(hours=1)
LAGS = (0, 1, 3, 6, 12, 24, 48, 72)
H = 96  # forecast hours needed for 3 complete calendar days from any issue hour

PRECIP_WORDS = ('Rain', 'Snow', 'Drizzle', 'Ice Pellets', 'Thunderstorm', 'Hail', 'Showers')


def is_precip(weather):
    """True if an ECCC 'Weather' string reports falling precipitation."""
    parts = [p.strip() for p in weather.split(',')]
    for p in parts:
        if 'Blowing Snow' in p or 'Drifting Snow' in p:
            continue
        if any(w in p for w in PRECIP_WORDS):
            return True
    return False


def cloud_class(weather):
    """0 clear/mainly clear, 1 mostly cloudy, 2 cloudy, None if not a sky report."""
    w = weather.strip()
    if w in ('Clear', 'Mainly Clear'):
        return 0
    if w == 'Mostly Cloudy':
        return 1
    if w == 'Cloudy':
        return 2
    return None


class Grid:
    """Hourly arrays from the first to the last observation (NaN = missing)."""

    def __init__(self, obs_path=None, raw_dir=None, extra_rows=()):
        rows = {}
        with open(obs_path or ROOT / 'observations.csv') as f:
            for r in csv.DictReader(f):
                rows[datetime.fromisoformat(r['time_lst'])] = (
                    float(r['temperature_c']), float(r['humidity_pct']), float(r['pressure_kpa']))
        for t, vals in extra_rows:
            rows[t] = vals
        self.start = min(rows)
        self.end = max(rows)
        n = int((self.end - self.start) / HOUR) + 1
        self.n = n
        self.times = [self.start + i * HOUR for i in range(n)]
        self.T = np.full(n, np.nan)
        self.RH = np.full(n, np.nan)
        self.P = np.full(n, np.nan)
        for t, (a, b, c) in rows.items():
            i = self.idx(t)
            self.T[i], self.RH[i], self.P[i] = a, b, c
        # weather labels
        self.precip = np.full(n, np.nan)   # 1 precip, 0 none, NaN unknown
        self.cloud = np.full(n, np.nan)    # 0/1/2 at sky-report hours
        raw_dir = Path(raw_dir or ROOT / 'raw')
        for p in sorted(raw_dir.glob('*.csv')):
            with p.open(encoding='utf-8-sig') as f:
                for r in csv.DictReader(f):
                    t = datetime.fromisoformat(r['Date/Time (LST)'])
                    if not (self.start <= t <= self.end):
                        continue
                    i = self.idx(t)
                    w = r.get('Weather')
                    if w is None or r.get('Temp (°C)', '') == '' and w in ('', 'NA'):
                        continue  # row missing entirely
                    synoptic = t.hour % 3 == 1
                    if w in ('', 'NA'):
                        # Non-synoptic hours only report notable weather; 'NA'
                        # there means nothing notable. At synoptic hours 'NA'
                        # is a genuinely missing report.
                        if not synoptic:
                            self.precip[i] = 0
                        continue
                    self.precip[i] = 1 if is_precip(w) else 0
                    c = cloud_class(w)
                    if c is not None:
                        self.cloud[i] = c
        hours = np.array([t.hour for t in self.times])
        self.hour = hours
        self.annual = np.array([math.tau * (t - datetime(t.year, 1, 1)).total_seconds()
                                / (86400 * 365.2425) for t in self.times])

    def idx(self, t):
        return int((t - self.start) / HOUR)

    def lag(self, arr, k):
        out = np.full(self.n, np.nan)
        if k == 0:
            return arr.copy()
        out[k:] = arr[:-k]
        return out

    def lead(self, arr, k):
        out = np.full(self.n, np.nan)
        out[:-k] = arr[k:]
        return out


def v3_features(g):
    """Vectorised copy of pi/station_features.predictors (51 base + 73 extra)."""
    S = []
    for L in LAGS:
        S.append(np.stack([g.lag(g.T, L), g.lag(g.RH, L), g.lag(g.P, L)], axis=1))
    clock = math.tau * g.hour / 24
    sh, ch = np.sin(clock), np.cos(clock)
    sy, cy = np.sin(g.annual), np.cos(g.annual)
    phase = np.stack([sh, ch, sy, cy, np.sin(2 * g.annual), np.cos(2 * g.annual)], axis=1)
    trend = [S[0] - s for s in S[1:]]
    base = np.concatenate(S + trend + [phase], axis=1)
    t, rh, p = base[:, 0], base[:, 1], base[:, 2]
    clk, ann = np.arctan2(sh, ch), np.arctan2(sy, cy)
    anomaly = (t - (7 - 14 * cy - 4 * sy)) / 10
    humidity = (rh - 70) / 25
    pressure = p - 100.5
    dt3, dh3, dp3 = base[:, 27], base[:, 28], base[:, 29]
    dt12, dh12, dp12 = base[:, 33], base[:, 34], base[:, 35]
    dt24, dh24, dp24 = base[:, 36], base[:, 37], base[:, 38]
    extra = [np.sin(2 * clk), np.cos(2 * clk), np.sin(3 * ann), np.cos(3 * ann)]
    factors = [np.ones(g.n), anomaly, humidity, pressure, dt3 / 5, dp3,
               dt12 / 8, dh12 / 30, dp12, dt24 / 8, dp24]
    for fct in factors:
        extra.extend(fct * z for z in (sh, ch, sy, cy))
    for a in (sh, ch):
        extra.extend(a * b for b in (sy, cy, np.sin(2 * clk), np.cos(2 * clk)))
    for val in (anomaly, humidity, pressure, dp3, dp12, dp24, dt24 / 8):
        extra.append(np.abs(val))
    extra.extend([anomaly * pressure, anomaly * dp12, anomaly * humidity,
                  dp12 * humidity, pressure * humidity, pressure * dp12,
                  dt12 * dp12, dt24 * dp24, dh24 * dp24, dh3 * dp3])
    return np.concatenate([base, np.stack(extra, axis=1)], axis=1)


def targets(g):
    """Hourly temperature for h=1..96 and calendar-day min/max for 3 days."""
    hourly = np.stack([g.lead(g.T, h) for h in range(1, H + 1)], axis=1)
    start = 23 - g.hour
    rows = np.arange(g.n)
    cols = start[:, None] + np.arange(72)[None, :]
    days = hourly[rows[:, None], cols].reshape(g.n, 3, 24)
    with np.errstate(all='ignore'):
        lows = days.min(axis=2)
        highs = days.max(axis=2)
    return hourly, lows, highs


def window_targets(g, arr, starts, length):
    """Generic: values of arr at origin+start..origin+start+length-1 (per row starts)."""
    leads = np.stack([g.lead(arr, h) for h in range(1, H + 1)], axis=1)
    rows = np.arange(g.n)
    cols = starts[:, None] + np.arange(length)[None, :]
    return leads[rows[:, None], cols]
