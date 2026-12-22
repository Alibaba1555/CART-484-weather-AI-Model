"""V5 offline model: training-side features (NumPy). Three sensors only: T, RH, station pressure.

The pure-Python runtime (weather_model_v5/forecast.py) re-implements these; check_v5.py compares them.
K = hours of usable history behind the issue hour. Anything older than K is replaced by
"the oldest known departure from the normal temperature for that date and hour" (T) or held (dew point, pressure).
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LAGS = (0, 1, 3, 6, 12, 24, 48, 72)
FINE = tuple(range(0, 25)) + tuple(range(27, 73, 3))
TIERS = (0, 1, 3, 6, 12, 24, 48)      # short-history models, by hours of history
LONG_K = (72, 168, 336, 720)


def hours(s):
    return int(np.datetime64(s, 'h').astype('int64'))


def clim_basis(times):
    """37 terms: 3 annual x 2 daily harmonics + linear trend. times = hours since 1970 (UTC-5 clock)."""
    t = np.asarray(times, np.float64)
    ann, clk = 2 * np.pi * t / (24 * 365.2425), 2 * np.pi * (t % 24) / 24
    a = [np.ones_like(t)] + [f(k * ann) for k in (1, 2, 3) for f in (np.sin, np.cos)]
    b = [np.ones_like(t)] + [f(k * clk) for k in (1, 2) for f in (np.sin, np.cos)]
    return np.stack([x * y for x in a for y in b] + [t / 87660.], -1)


def dew(T, RH):
    g = np.log(np.clip(RH, 3, 100) / 100) + 17.625 * T / (243.04 + T)
    return 243.04 * g / (17.625 - g)


def rh_from(T, Td):
    return np.clip(100 * np.exp(17.625 * Td / (243.04 + Td) - 17.625 * T / (243.04 + T)), 3, 100)


class Series:
    """Continuous hourly A (temperature departure), Td, P with short gaps interpolated."""
    def __init__(s, T, RH, P, times, coef=None, fit_before=None):
        s.times = times
        B = clim_basis(times)
        if coef is None:
            ok = np.isfinite(T) & (times < fit_before)
            coef = np.linalg.lstsq(B[ok][::7], T[ok][::7].astype(np.float64), rcond=None)[0]
        s.coef = np.asarray(coef, np.float64)
        s.C = B @ s.coef
        i = np.arange(len(T))
        fill = lambda a: np.interp(i, i[np.isfinite(a)], a[np.isfinite(a)].astype(np.float64))
        s.A, s.Td, s.P = fill(T - s.C), fill(dew(T.astype(np.float64), RH.astype(np.float64))), fill(P)
        s.RH = fill(RH)
        s.cs = {k: np.concatenate([[0], np.cumsum(getattr(s, k))]) for k in ('A', 'Td', 'P')}

    def clim(s, idx, lag):
        return s.C[idx - lag]

    def mean(s, k, idx, w, back=0):
        """Mean of the w hours ending `back` hours before idx."""
        c = s.cs[k]; e = idx - back + 1
        return (c[e] - c[e - w]) / w


def base125(S, idx, K, hour, annual, decyear):
    """The 125 v4 inputs, with samples older than K hours replaced."""
    smp = []
    for L in LAGS:
        j = idx - min(L, K)
        T = S.clim(idx, L) + S.A[j]
        RH = S.RH[j] if L <= K else rh_from(T, S.Td[j])
        smp.append(np.stack([T, RH, S.P[j]], 1))
    clock = 2 * np.pi * hour / 24
    sh, ch, sy, cy = np.sin(clock), np.cos(clock), np.sin(annual), np.cos(annual)
    base = np.concatenate(smp + [smp[0] - q for q in smp[1:]]
                          + [np.stack([sh, ch, sy, cy, np.sin(2 * annual), np.cos(2 * annual)], 1)], 1)
    t, rh, p = base[:, 0], base[:, 1], base[:, 2]
    clk, ann = np.arctan2(sh, ch), np.arctan2(sy, cy)
    an, hu, pr = (t - (7 - 14 * cy - 4 * sy)) / 10, (rh - 70) / 25, p - 100.5
    dt3, dh3, dp3 = base[:, 27:30].T; dt12, dh12, dp12 = base[:, 33:36].T; dt24, dh24, dp24 = base[:, 36:39].T
    ex = [np.sin(2 * clk), np.cos(2 * clk), np.sin(3 * ann), np.cos(3 * ann)]
    for f in [np.ones(len(t)), an, hu, pr, dt3 / 5, dp3, dt12 / 8, dh12 / 30, dp12, dt24 / 8, dp24]:
        ex += [f * z for z in (sh, ch, sy, cy)]
    for a in (sh, ch):
        ex += [a * b for b in (sy, cy, np.sin(2 * clk), np.cos(2 * clk))]
    ex += [np.abs(v) for v in (an, hu, pr, dp3, dp12, dp24, dt24 / 8)]
    ex += [an * pr, an * dp12, an * hu, dp12 * hu, pr * hu, pr * dp12, dt12 * dp12, dt24 * dp24, dh24 * dp24, dh3 * dp3]
    X = np.concatenate([base, np.stack(ex, 1), ((decyear - 2000) / 10)[:, None]], 1)
    X[np.abs(X) < 1e-9] = 0
    return X.astype(np.float32)


def extra(S, idx, K):
    """Additional inputs for the V5 network (needs K >= 72)."""
    A, Td, P = S.A, S.Td, S.P
    T0 = S.C[idx] + A[idx]
    F = []
    for L in FINE:
        F += [A[idx - L], Td[idx - L], P[idx - L]]
    F.append(T0 - Td[idx])
    win = np.stack([idx - j for j in range(72)], 1)
    for w in (6, 12, 24, 72):
        for k, v in (('A', A), ('Td', Td), ('P', P)):
            q = v[win[:, :w]]; m = q.mean(1)
            F += [m, v[idx] - m]
            if k != 'Td':
                F += [q.std(1), q.min(1) - v[idx], q.max(1) - v[idx]]
    for w in (168, 336, 720):
        F += [S.mean(k, idx, min(w, K)) for k in ('A', 'P', 'Td')]
    for d in (96, 120, 144, 168):
        b = min(d, K - 23)
        F += [S.mean('A', idx, 24, b), S.mean('P', idx, 24, b)]
    for k in (1, 2, 3, 6):
        F += [P[idx] - P[idx - k], P[idx] - 2 * P[idx - k] + P[idx - 2 * k], Td[idx] - Td[idx - k]]
    F.append(np.full(len(idx), min(K, 720) / 720.))
    return np.stack(F, 1).astype(np.float32)


class Net:
    """Small multi-output network, smoothed-L1 loss, Adam, dropout. Plain NumPy."""
    def __init__(s, sizes, seed=0):
        r = s.r = np.random.default_rng(seed)
        s.W = [(r.standard_normal((a, b)) * np.sqrt(2 / a)).astype('f4') for a, b in zip(sizes, sizes[1:])]
        s.W[-1] *= .05
        s.b = [np.zeros(b, 'f4') for b in sizes[1:]]

    def fit(s, Z, Y, epochs=3, bs=1024, lr=1.5e-3, wd=1e-2, drop=(.1, .4, .3), delta=.1):
        r, P, L = s.r, s.W + s.b, len(s.W)
        M = [np.zeros_like(p) for p in P]; V = [np.zeros_like(p) for p in P]
        steps, k = epochs * (len(Z) // bs), 0
        for _ in range(epochs):
            perm = r.permutation(len(Z))
            for j in range(0, len(perm) - bs + 1, bs):
                i = np.sort(perm[j:j + bs]); a, y, H, Q = Z[i], Y[i], [], []
                for l in range(L):
                    m = (r.random(a.shape, dtype='f4') >= drop[l]).astype('f4') / (1 - drop[l])
                    a = a * m; H.append(a); Q.append(m)
                    a = a @ s.W[l] + s.b[l]
                    if l < L - 1: a = np.maximum(a, 0)
                e = np.clip((a - y) / delta, -1, 1) / (bs * y.shape[1] ** .5)
                gW, gb = [0] * L, [0] * L
                for l in range(L - 1, -1, -1):
                    gW[l], gb[l] = H[l].T @ e, e.sum(0)
                    if l: e = (e @ s.W[l].T) * (H[l] != 0) * Q[l]
                k += 1; lk = lr * min(1, k / 200) * .5 * (1 + np.cos(np.pi * k / steps))
                for q, g in enumerate(gW + gb):
                    M[q] += .1 * (g - M[q]); V[q] += .001 * (g * g - V[q])
                    if q < L: P[q] -= lk * wd * P[q]
                    P[q] -= lk * (M[q] / (1 - .9 ** k)) / (np.sqrt(V[q] / (1 - .999 ** k)) + 1e-8)
        return s

    def predict(s, Z):
        a = Z
        for l in range(len(s.W)):
            a = a @ s.W[l] + s.b[l]
            if l < len(s.W) - 1: a = np.maximum(a, 0)
        return a


def ridge(X, Y, lam):
    mu, sd = X.mean(0, dtype='f8'), X.std(0, dtype='f8'); sd[sd < 1e-6] = 1
    Z = ((X - mu) / sd).astype('f4'); b = Y.mean(0, dtype='f8')
    G = (Z.T @ Z).astype('f8')
    W = np.linalg.solve(G + lam * len(X) * np.eye(G.shape[0]), (Z.T @ (Y - b).astype('f4')).astype('f8'))
    return mu.astype('f4'), sd.astype('f4'), W.astype('f4'), b.astype('f4')


def ridge_predict(X, p):
    return ((X - p[0]) / p[1]) @ p[2] + p[3]
