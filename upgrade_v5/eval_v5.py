"""Score V5 against v4 on one held-out period, through the real runtime.
python eval_v5.py CUT END ARRAYS OUTDIR   (both models are fitted only on labels before CUT)"""
import json, os, sys, time
import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from fit_v5 import *
    import simulate as S
    from bench import daily_from
    cut, end, arr, out = sys.argv[1:5]; t0 = time.time()
    z = np.load(arr); d = prepare({k: z[k] for k in ('XX', 'temp', 'rhp', 'precip', 'cloud', 'ok', 'hour', 'times', 'T', 'RH', 'P')})
    a, b = f'{out}/v4_{cut}.gz', f'{out}/v5_{cut}.gz'
    if not os.path.exists(b):
        fit_v4(d, hours(cut), a); merge(a, fit_new(d, hours(cut)), b)
    print('fitted', round(time.time() - t0), flush=True)
    idx = np.where(d.ok & (d.times >= hours(cut)) & (d.times < hours(end)))[0]
    pool = S.Pool(2, S.init, (arr, b)); p = S.run(pool, idx, max_gap=24)
    v5, v4, Y = p[:, :102], p[:, 118:220], d.temp[idx]
    def pub(q):
        lo, hi = daily_from(q[:, :96], q[:, 96:99], q[:, :96], d.hour[idx], highs_direct=q[:, 99:102]); return np.concatenate([q[:, :96], lo, hi], 1)
    B = dict(h1_12=slice(0, 12), h1_24=slice(0, 24), h25_48=slice(24, 48), h49_72=slice(48, 72), lo1=[96], hi1=[99], lo2=[97], hi2=[100], lo3=[98], hi3=[101])
    e5, e4 = np.abs(pub(v5) - Y), np.abs(pub(v4) - Y); wk = (d.times[idx] - d.times[idx][0]) // 168; R = np.random.default_rng(0); rep = {'n': len(idx)}
    for k, s in B.items():
        x, y = e4[:, s].mean(1), e5[:, s].mean(1); W = [np.where(wk == w)[0] for w in np.unique(wk)]; g = []
        for _ in range(2000):
            q = np.concatenate([W[j] for j in R.integers(0, len(W), len(W))]); g.append(100 * (1 - y[q].mean() / x[q].mean()))
        rep[k] = dict(v4=round(x.mean(), 3), v5=round(y.mean(), 3), gain=round(100 * (1 - y.mean() / x.mean()), 2), ci=[round(c, 2) for c in np.percentile(g, [2.5, 97.5])]); print(k, rep[k], flush=True)
    def rel(P, y):
        ok = np.isfinite(y); P, y = P[ok], y[ok]; c = np.minimum((P * 5).astype(int), 4)
        return [(round(100 * P[c == i].mean()), round(100 * y[c == i].mean()), int((c == i).sum())) for i in range(5) if (c == i).sum() > 30]
    pr = d.precip[idx]; rep['reliability'] = dict(hourly=rel(p[:, 102:114].ravel(), pr[:, :12].ravel()), next12h=rel(p[:, 114], pr[:, 12]), day1=rel(p[:, 115], pr[:, 13]), day2=rel(p[:, 116], pr[:, 14]))
    print('reliability (forecast %, observed %, n)', rep['reliability'], flush=True)
    sub = idx[::19]; rep['scenarios'] = {}
    for name, a_ in {'full': {}, 'first reading only': dict(keep=(0, 0, 'only')), '1 h history': dict(keep=(0, 1, 'only')), '3 h history': dict(keep=(0, 3, 'only')), '6 h history': dict(keep=(0, 6, 'only')),
                     '12 h history': dict(keep=(0, 12, 'only')), '24 h history': dict(keep=(0, 24, 'only')), '1 h outage, 1 h ago': dict(keep=(1, 2, 'gap')), '3 h outage, 1 h ago': dict(keep=(1, 4, 'gap')),
                     '12 h outage, 1 h ago': dict(keep=(1, 13, 'gap')), '12 h outage, 6 h ago': dict(keep=(6, 18, 'gap')), 'sensor +2 C, uncalibrated': dict(bias=2)}.items():
        q = S.run(pool, sub, **{'max_gap': 24, **a_}); s = S.score(q, sub, d.temp, d.precip); rep['scenarios'][name] = {k: round(float(v), 3) for k, v in s.items()}; S.show(name, s)
    json.dump(rep, open(f'{out}/report_v5_{cut}.json', 'w'), indent=1); print('done', round(time.time() - t0)); pool.terminate()
