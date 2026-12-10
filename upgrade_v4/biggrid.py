"""Dense hourly grid for 1953-2026 with the same interface as data.Grid."""
from datetime import datetime, timedelta

import numpy as np

import bigdata
from data import is_precip, cloud_class

HOUR = timedelta(hours=1)


class BigGrid:
    def __init__(self, end=None):
        d = bigdata.load()
        T = d['T'].astype(np.float64)
        last = int(np.where(np.isfinite(T))[0].max())
        n = last + 1 if end is None else int((end - bigdata.START).total_seconds() // 3600) + 1
        self.start = bigdata.START
        self.n = n
        self.T = T[:n]
        self.RH = d['RH'][:n].astype(np.float64)
        self.P = d['P'][:n].astype(np.float64)
        W = d['W'][:n]
        cid = d['clim_id'][:n]
        self.station = cid
        stamps = np.datetime64('1953-01-01T00', 'h') + np.arange(n).astype('timedelta64[h]')
        self.stamps = stamps
        self.hour = (np.arange(n) % 24).astype(np.int64)
        years = stamps.astype('datetime64[Y]')
        jan1 = years.astype('datetime64[h]')
        secs = (stamps - jan1).astype(np.int64) * 3600.0
        self.annual = 2 * np.pi * secs / (86400 * 365.2425)
        self.year = years.astype(int) + 1970
        self.decimal_year = self.year + secs / (86400 * 365.2425)
        self.end = bigdata.START + (n - 1) * HOUR
        # weather labels
        self.precip = np.full(n, np.nan)
        self.cloud = np.full(n, np.nan)
        syn = self.hour % 3 == 1
        cache = {}
        for i in range(n):
            w = W[i]
            if w == 'None':
                continue
            if w in ('', 'NA'):
                # New automatic station: a blank non-synoptic report means
                # nothing notable. Old station reported every hour, so a blank
                # there is simply missing.
                if cid[i] == 2 and not syn[i]:
                    self.precip[i] = 0
                continue
            if w not in cache:
                cache[w] = (1.0 if is_precip(w) else 0.0, cloud_class(w))
            p, c = cache[w]
            self.precip[i] = p
            if c is not None:
                self.cloud[i] = c

    @property
    def times(self):
        if not hasattr(self, '_times'):
            self._times = [self.start + i * HOUR for i in range(self.n)]
        return self._times

    def idx(self, t):
        return int((t - self.start) / HOUR)

    def lag(self, arr, k):
        out = np.full(self.n, np.nan)
        if k == 0:
            return arr.astype(np.float64).copy()
        out[k:] = arr[:-k]
        return out

    def lead(self, arr, k):
        out = np.full(self.n, np.nan)
        out[:-k] = arr[k:]
        return out
