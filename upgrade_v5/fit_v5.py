"""Fit and export the V5 offline model. Used by train_v5.py and eval_v5.py."""
import gzip, struct, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (HERE, ROOT / 'upgrade_v4'):
    sys.path.insert(0, str(p))
from v5lib import *          # noqa
import recipe_big as RB      # noqa
from train_v4 import write_model  # noqa

TIERS = (0, 1, 6, 12)
W_NET = 0.5
MAGIC = b'C484v5\0\0'


def prepare(z):
    """z: dict of arrays (XX, temp, rhp, precip, cloud, ok, hour, times, T, RH, P)."""
    t = z['times']; yr = t.astype('datetime64[h]').astype('datetime64[Y]')
    sec = (t - yr.astype('datetime64[h]').astype('int64')) / 24.
    d = SimpleNamespace(**z, n=len(t), annual=2 * np.pi * sec / 365.2425, dec=yr.astype(int) + 1970 + sec / 365.2425)
    d.D = SimpleNamespace(hour=d.hour, times=t.astype('datetime64[h]'))
    d.TG = SimpleNamespace(temp=d.temp, rhp=d.rhp, precip=d.precip, cloud=d.cloud)
    return d


def fit_v4(d, cut, path, log=print):
    m = RB.fit(d.D, d.TG, d.XX, d.ok & (d.times + 96 < cut), log=log)
    write_model(path, m)


def fit_new(d, cut, log=print):
    """The parts V5 adds: normal temperature, short-history ridges, network."""
    t0 = time.time(); h = d.hour
    S = Series(d.T, d.RH, d.P, d.times, fit_before=cut)
    tr = np.where(d.ok & (d.times + 96 < cut) & (np.arange(d.n) > 800))[0]
    out = {'clim': ('d', S.coef), 'cfg.tiers': ('i', TIERS), 'cfg.w_net': ('f', [W_NET])}
    s2 = tr[::2]; s2 = s2[np.isfinite(d.rhp[s2]).all(1)]
    Y2 = np.concatenate([d.temp[s2], d.rhp[s2]], 1)
    def put(name, q):
        for k, a in zip(('mean', 'scale', 'W', 'b'), (q[0], q[1], q[2].T, q[3])): out[f'{name}.{k}'] = ('f', a)
    for K in TIERS:
        X = base125(S, s2, K, h[s2], d.annual[s2], d.dec[s2])
        put('K%02d.P' % K, ridge(X, Y2, .01))
        for g in range(8):
            m = ((h[s2] - (g * 3 + 1) + 3) % 24) <= 6
            put('K%02d.G%d' % (K, g), ridge(X[m], Y2[m], .03))
    log(f'  short-history models {time.time()-t0:.0f}s')
    # network on top of the v4 ridge
    c = RB.CFG; mask = np.zeros(d.n, bool); mask[np.where(d.ok & (d.times + 96 < cut))[0]] = True
    L = RB.ridge32(d.XX[mask], d.temp[mask], c['L_lam']); P = RB._perhour(d.XX, d.temp, mask, c['S_lam'], c['S_half'], h)
    R = d.temp[tr] - RB._ridge_blend(d.XX[tr], h[tr], L, P, c['w_temp']); rs = R.std(0); R = (R / rs).astype('f4')
    pick = np.random.default_rng(0).choice(4, len(tr), p=[.15, .15, .1, .6])
    E = np.empty((len(tr), extra(S, tr[:2], 720).shape[1]), 'f4')
    for a, K in enumerate(LONG_K):
        r = np.where(pick == a)[0]
        for q in np.array_split(r, 8): E[q] = extra(S, tr[q], K)
    F = np.concatenate([d.XX[tr], E], 1); mu = F.mean(0, dtype='f8').astype('f4'); sd = F.std(0, dtype='f8').astype('f4'); sd[sd < 1e-6] = 1
    F -= mu; F /= sd; np.clip(F, -8, 8, out=F)
    net = Net((F.shape[1], 512, 192, 102), 3).fit(F, R)
    out.update({'N.mu': ('f', mu), 'N.sd': ('f', sd), 'N.rs': ('f', rs)})
    for i, (W, b) in enumerate(zip(net.W, net.b)): out[f'N.W{i}'] = ('f', W.T); out[f'N.b{i}'] = ('f', b)
    log(f'  network {time.time()-t0:.0f}s')
    return out


def merge(v4_path, new, path):
    """Append the new blocks to a v4 weights file."""
    raw = gzip.open(v4_path, 'rb').read(); n, count = struct.unpack('<II', raw[8:16])
    with gzip.GzipFile(path, 'wb', compresslevel=9, mtime=0) as f:
        f.write(MAGIC + struct.pack('<II', n, count + len(new)) + raw[16:])
        for name, (code, a) in new.items():
            a = np.ascontiguousarray(a, {'f': '<f4', 'd': '<f8', 'i': '<i4'}[code]).ravel(); b = name.encode()
            f.write(struct.pack('<H', len(b)) + b + code.encode() + struct.pack('<I', a.size) + a.tobytes())
