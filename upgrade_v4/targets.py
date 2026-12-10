"""Training targets on the dense hourly grid (shared by evaluation and export)."""
import numpy as np


class Targets:
    """All training targets on the dense grid (computed once)."""

    def __init__(self, D):
        g = D.g
        self.temp = np.concatenate([D.Y, D.lo, D.hi], axis=1)                      # (n,102)
        self.rhp = np.concatenate([np.stack([g.lead(g.RH, h) for h in range(1, 13)], 1),
                                   np.stack([g.lead(g.P, h) for h in range(1, 13)], 1)], 1)  # (n,24)
        PL = np.stack([g.lead(g.precip, h) for h in range(1, 97)], 1)
        start = 23 - g.hour
        rows = np.arange(g.n)
        days = PL[rows[:, None], start[:, None] + np.arange(72)[None, :]].reshape(g.n, 3, 24)
        known = np.isfinite(days).sum(2)
        anyp = np.nanmax(np.where(np.isfinite(days), days, 0), axis=2)
        pop = np.where((anyp == 1) | (known >= 20), anyp, np.nan)
        k12 = np.isfinite(PL[:, :12]).sum(1)
        a12 = np.nanmax(np.where(np.isfinite(PL[:, :12]), PL[:, :12], 0), 1)
        pop12 = np.where((a12 == 1) | (k12 >= 10), a12, np.nan)
        self.precip = np.concatenate([PL[:, :12], pop12[:, None], pop], 1)          # (n,16)
        # cloud class at the synoptic report nearest to each of the next 12 hours
        cl = []
        for h in range(1, 13):
            tgt_hour = (g.hour + h) % 24
            off = np.where(tgt_hour % 3 == 1, 0, np.where(tgt_hour % 3 == 2, -1, 1))
            lead = h + off
            arr = np.full(g.n, np.nan)
            for o in (-1, 0, 1):
                m = off == o
                arr[m] = g.lead(g.cloud, h + o)[m] if h + o > 0 else g.cloud[m]
            cl.append(arr)
        CLD = np.stack(cl, 1)
        # daily cloudiness class from the mean synoptic class of each calendar day
        CL96 = np.stack([g.lead(g.cloud, h) for h in range(1, 97)], 1)
        cd = CL96[rows[:, None], start[:, None] + np.arange(72)[None, :]].reshape(g.n, 3, 24)
        cnt = np.isfinite(cd).sum(2)
        with np.errstate(all='ignore'):
            mean_c = np.nanmean(cd, axis=2)
        dcls = np.where(cnt >= 5, np.where(mean_c < 2 / 3, 0, np.where(mean_c < 4 / 3, 1, 2)), np.nan)
        self.cloud = np.concatenate([CLD, dcls], 1)                                  # (n,15)
