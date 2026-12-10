"""Rolling, season-covering benchmark shared by all experiments."""
import sys
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from data import Grid, v3_features, targets, H, HOUR  # noqa: E402

VAL_BLOCKS = [('2024-11-11', '2025-02-11'), ('2025-02-11', '2025-05-11'),
              ('2025-05-11', '2025-08-11'), ('2025-08-11', '2025-11-11')]
TEST_BLOCKS = [('2025-11-11', '2026-02-11'), ('2026-02-11', '2026-05-11'),
               ('2026-05-11', '2026-08-11'), ('2026-08-11', '2026-11-11')]
BANDS = ((0, 12), (0, 24), (24, 48), (48, 72))
BLEND = np.clip((23 - np.arange(H)) / 12, 0, 1)


class Data:
    def __init__(self, grid=None):
        self.g = g = grid or Grid()
        X3 = v3_features(g)
        # Terms such as cos(2*clock) are exactly zero at some hours but come out
        # as +/-1e-16 with an arbitrary sign; snap them so every platform agrees.
        X3[np.abs(X3) < 1e-9] = 0.0
        self.X3 = X3.astype(np.float32)
        del X3
        Y, lo, hi = targets(g)
        self.Y, self.lo, self.hi = Y.astype(np.float32), lo.astype(np.float32), hi.astype(np.float32)
        del Y, lo, hi
        self.times = g.stamps if hasattr(g, 'stamps') else np.array(g.times, dtype='datetime64[h]')
        self.hour = g.hour
        self.T0 = g.T
        feat_ok = np.isfinite(self.X3).all(axis=1)
        self.label_ok = np.isfinite(self.Y).all(axis=1) & np.isfinite(self.lo).all(axis=1) & np.isfinite(self.hi).all(axis=1)
        self.ok = feat_ok & self.label_ok
        self.feat_ok = feat_ok
        # previous 24 hours complete (legacy training rule)
        Tfin = np.isfinite(g.T).astype(int)
        c = np.concatenate([[0], np.cumsum(Tfin)])
        prev24 = np.zeros(g.n, bool)
        i = np.arange(23, g.n)
        prev24[23:] = (c[i + 1] - c[i - 23]) == 24
        self.prev24 = prev24

    def before(self, cutoff):
        """Origins whose labels all end before cutoff."""
        cut = np.datetime64(cutoff, 'h')
        return self.ok & (self.times + np.timedelta64(H, 'h') < cut)

    def block(self, lo, hi):
        return self.ok & (self.times >= np.datetime64(lo, 'h')) & (self.times < np.datetime64(hi, 'h'))


def ridge_fit(x, y, lam_per_n, std_ddof=0):
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1
    z = (x - mean) / scale
    b = y.mean(axis=0)
    w = np.linalg.solve(z.T @ z + len(x) * lam_per_n * np.eye(z.shape[1]), z.T @ (y - b))
    return mean, scale, w, b


def ridge_multi(x, y, lams):
    """Fit several penalties sharing one Gram matrix."""
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1
    z = (x - mean) / scale
    b = y.mean(axis=0)
    G, R = z.T @ z, z.T @ (y - b)
    out = {}
    for lam in lams:
        out[lam] = (mean, scale, np.linalg.solve(G + len(x) * lam * np.eye(z.shape[1]), R), b)
    return out


def ridge_apply(x, params):
    mean, scale, w, b = params
    return (x - mean) / scale @ w + b


def daily_from(hourly_for_highs, lows_direct, hourly_public, hour, highs_direct=None):
    """v3 publication rules: high = max of hourly (or direct), low = min(direct, high),
    day-1 range widened to include the visible 12 hourly values."""
    n = len(hour)
    start = 23 - hour
    rows = np.arange(n)
    cols = start[:, None] + np.arange(72)[None, :]
    days = hourly_for_highs[rows[:, None], cols].reshape(n, 3, 24)
    highs = days.max(axis=2) if highs_direct is None else highs_direct.copy()
    lows = np.minimum(lows_direct, highs)
    for i in range(n):
        s = start[i]
        if s < 12:
            vis = hourly_public[i, s:12]
            lows[i, 0] = min(lows[i, 0], vis.min())
            highs[i, 0] = max(highs[i, 0], vis.max())
    return lows, highs


def score(D, mask, hourly, lows, highs):
    Y, lo, hi = D.Y[mask], D.lo[mask], D.hi[mask]
    err = np.abs(hourly - Y)
    out = {f'h{a+1}-{b}': float(err[:, a:b].mean()) for a, b in BANDS}
    for d in range(3):
        out[f'lo{d+1}'] = float(np.abs(lows[:, d] - lo[:, d]).mean())
        out[f'hi{d+1}'] = float(np.abs(highs[:, d] - hi[:, d]).mean())
    out['n'] = int(mask.sum())
    return out


def pooled(results):
    """Average block scores weighted by origin counts."""
    keys = [k for k in results[0] if k != 'n']
    n = np.array([r['n'] for r in results])
    return {k: float(np.average([r[k] for r in results], weights=n)) for k in keys} | {'n': int(n.sum())}


# ---------------------------------------------------------------- v3 recipe
def fit_v3(D, cutoff, hourly_alpha=0.01, daily_alpha=0.05):
    train = D.before(cutoff)
    six = D.hour % 6 == 0
    leg = train & six & D.prev24
    base = D.X3[leg, :51]
    deltas = D.Y[leg] - base[:, :1]
    mean, scale = base.mean(axis=0), base.std(axis=0)
    z = (base - mean) / scale
    bias = deltas.mean(axis=0)
    w = np.linalg.solve(z.T @ z + 100 * np.eye(51), z.T @ (deltas - bias))
    legacy = (mean, scale, w, bias)
    yy = np.concatenate([D.Y, D.lo, D.hi], axis=1)
    fits = ridge_multi(D.X3[train], yy[train], (hourly_alpha, daily_alpha))
    return dict(legacy=legacy, short=fits[hourly_alpha], daily=fits[daily_alpha])


def predict_v3(D, model, mask):
    x = D.X3[mask]
    old = ridge_apply(x[:, :51], model['legacy']) + x[:, :1]
    short = ridge_apply(x, model['short'])[:, :96]
    lows_direct = ridge_apply(x, model['daily'])[:, 96:99]
    new = old + BLEND * (short - old)
    lows, highs = daily_from(old, lows_direct, new, D.hour[mask])
    return new, lows, highs


def run(D, fit, predict, blocks, verbose=True, label=''):
    res = []
    for lo, hi in blocks:
        m = fit(D, lo)
        mask = D.block(lo, hi)
        res.append(score(D, mask, *predict(D, m, mask)))
    p = pooled(res)
    if verbose:
        print(label.ljust(28), ' '.join(f'{k}:{v:.3f}' for k, v in p.items() if k != 'n'), 'n=', p['n'], flush=True)
    return p, res
