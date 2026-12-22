"""Fit V5 on everything and export weather_model_v5/weights.bin.gz.

python upgrade_v5/train_v5.py [--arrays cache.npz]

V5 keeps the shipped v4 weights and adds the network, the short-history models and the
normal-temperature curve. Run from the project root after weather_model_v4/ exists.
Checks that the standard-library runtime reproduces the NumPy pipeline.
"""
import argparse, json, os, random, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_v5 import *

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--arrays'); ap.add_argument('--out', default=str(ROOT / 'weather_model_v5' / 'weights.bin.gz'))
    ap.add_argument('--v4', default=str(ROOT / 'weather_model_v4' / 'weights.bin.gz')); a = ap.parse_args(); t0 = time.time()
    keys = ('XX', 'temp', 'rhp', 'precip', 'cloud', 'ok', 'hour', 'times', 'T', 'RH', 'P')
    if a.arrays:
        z = np.load(a.arrays); z = {k: z[k] for k in keys}
    else:
        from eval_big import setup
        g, D, TG, XX = setup()
        z = dict(XX=XX, temp=TG.temp.astype('f4'), rhp=TG.rhp.astype('f4'), precip=TG.precip.astype('f4'), cloud=TG.cloud.astype('f4'),
                 ok=D.ok, hour=D.hour, times=D.times.astype('int64'), T=g.T.astype('f4'), RH=g.RH.astype('f4'), P=g.P.astype('f4'))
    d = prepare(z); cut = int(d.times[-1]) + 1000
    new = fit_new(d, cut); merge(a.v4, new, a.out)
    # parity: network and short-history models, NumPy vs runtime
    sys.path.insert(0, str(ROOT / 'weather_model_v5'))
    import simulate as S
    S.Z.update({k: z[k] for k in ('T', 'RH', 'P', 'times')}); m = S.F.load_model(a.out)
    Se = Series(d.T, d.RH, d.P, d.times, coef=new['clim'][1]); F = S.F
    ok = np.where(d.ok & (np.arange(d.n) > 1000))[0]; sm = sorted(random.Random(1).sample(list(ok), 200)); w1 = w2 = 0; tm = []
    for i in sm:
        q = np.array([i]); now = S.E0 + int(d.times[i]) * S.H
        r = {now - l * S.H: tuple(float(z[k][i - l]) for k in ('T', 'RH', 'P')) for l in range(721) if np.isfinite(z['T'][i - l]) and np.isfinite(z['RH'][i - l]) and np.isfinite(z['P'][i - l])}
        t1 = time.perf_counter(); h = F.History(r, now, m['clim'], 999); F.predict(h, m); tm.append(time.perf_counter() - t1)
        if h.K < 720: continue
        x = np.concatenate([d.XX[q], extra(Se, q, 720)], 1); mu, sd = new['N.mu'][1], new['N.sd'][1]; v = np.clip((x - mu) / sd, -8, 8)
        for l in range(3):
            v = v @ new[f'N.W{l}'][1].T + new[f'N.b{l}'][1]
            if l < 2: v = np.maximum(v, 0)
        got = F._network(F._base_features(h.samples(72), now), F._extra_features(h), m); w1 = max(w1, np.abs(np.array(got) - (v * new['N.rs'][1])[0]).max())
        X = base125(Se, q, 6, d.hour[q], d.annual[q], d.dec[q]); P = lambda n: (X - new[n + '.mean'][1]) / new[n + '.scale'][1] @ new[n + '.W'][1].T + new[n + '.b'][1]
        xs = F._base_features(h.samples(6), now); w2 = max(w2, np.abs(np.array(F._ridge(xs, m, 'K06.P')) - P('K06.P')[0])[:102].max())
    rep = dict(trained_to=str(np.datetime64(int(d.times[d.ok][-1]), 'h')), weights_mb=round(os.path.getsize(a.out) / 1e6, 2), max_diff_network_c=float(w1), max_diff_short_c=float(w2), forecast_ms_median=round(1000 * float(np.median(tm)), 1))
    print(rep, round(time.time() - t0)); (HERE / 'export_summary_v5.json').write_text(json.dumps(rep, indent=1))
