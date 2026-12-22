"""Replay history through the real runtime under start-up, outage and calibration scenarios."""
import sys
from datetime import datetime, timedelta
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'weather_model_v5'))
import forecast as F  # noqa
E0 = datetime(1970, 1, 1); H = timedelta(hours=1)
Z = {}


def init(arrays, weights):
    z = np.load(arrays); Z.update({k: z[k] for k in ('T', 'RH', 'P', 'times', 'temp', 'precip')}); Z['m'] = F.load_model(weights)


def one(a):
    i, keep, max_gap, bias = a          # keep(lag) says which hours exist
    now = E0 + int(Z['times'][i]) * H; r = {}
    for lag in range(0, 721):
        if keep is not None and not keep[0] <= lag <= keep[1] and keep[2] == 'only': continue
        if keep is not None and keep[2] == 'gap' and keep[0] <= lag < keep[1]: continue
        v = [float(Z[k][i - lag]) for k in ('T', 'RH', 'P')]
        if all(map(np.isfinite, v)):
            if bias: v[1] = F._rh(v[0] + bias, F._dew(v[0], v[1])); v[0] += bias
            r[now - lag * H] = tuple(v)
    h = F.History(r, now, Z['m']['clim'], max_gap); o = F.predict(h, Z['m'])
    lo = [min(a, b) for a, b in zip(o['lows'], o['highs'])]
    return o['hourly'] + lo + o['highs'] + o['precip_hourly'] + [o['precip_12h']] + o['precip_days'] + o['v4_temps']


def score(p, idx, temp, precip):
    e = np.abs(p[:, :102] - temp[idx]).mean(0); q = precip[idx]; b = np.nanmean((p[:, 102:118] - q) ** 2, 0)
    return dict(h1_12=e[:12].mean(), h1_24=e[:24].mean(), h25_48=e[24:48].mean(), h49_72=e[48:72].mean(), lo1=e[96], hi1=e[99],
                lo3=e[98], hi3=e[101], rain12h=b[12], rain_d1=b[13])


def run(pool, idx, keep=None, max_gap=F.MAX_GAP, bias=0):
    return np.array(pool.map(one, [(int(i), keep, max_gap, bias) for i in idx], chunksize=8))


def show(name, s):
    print(name.ljust(26), ' '.join(f'{k} {v:.3f}' for k, v in s.items()), flush=True)
