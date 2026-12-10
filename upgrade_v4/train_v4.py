"""Fit the v4 model on the full 1953-2026 archive, export it for the Pi and verify.

python upgrade_v4/train_v4.py [--cutoff YYYY-MM-DD]

Writes weather_model_v4/weights.bin.gz and example_forecast.json, then checks that
the stdlib runtime reproduces the NumPy/LightGBM predictions.
"""
import argparse
import csv
import gzip
import json
import random
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import recipe_big as RB  # noqa: E402
from eval_big import setup  # noqa: E402
from gbm_export import flatten, predict_flat  # noqa: E402

OUT = ROOT / 'weather_model_v4'
MAGIC = b'C484v4\0\0'


def write_model(path, m, n_features=125):
    blocks = []

    def add(name, arr, code):
        arr = np.ascontiguousarray(arr, dtype={'f': '<f4', 'd': '<f8', 'i': '<i4', 'h': '<i2'}[code])
        blocks.append((name, code, arr.ravel()))

    def ridge(name, params):
        mean, scale, W, b = params
        add(name + '.mean', mean, 'f')
        add(name + '.scale', scale, 'f')
        add(name + '.W', np.asarray(W).T, 'f')  # outputs x features
        add(name + '.b', b, 'f')

    def booster(name, bst):
        fl = flatten(bst)
        add(name + '.feat', fl['feat'], 'h')
        add(name + '.thr', fl['thr'], 'f')
        add(name + '.left', fl['left'], 'h')
        add(name + '.right', fl['right'], 'h')
        add(name + '.leaf', fl['leaf'], 'f')
        add(name + '.roots', fl['roots'], 'h')
        return fl

    ridge('T_L', m['T_L'])
    for h in range(24):
        ridge('T_S%02d' % h, m['T_S'][h])
    ridge('R_L', m['R_L'])
    for h in range(24):
        ridge('R_S%02d' % h, m['R_S'][h])
    flats = {}
    for k, b in enumerate(m['T_G']):
        flats['TG%02d' % k] = booster('TG%02d' % k, b)
    for j, b in enumerate(m['precip']):
        flats['PG%02d' % j] = booster('PG%02d' % j, b)
    for j, b in enumerate(m['cloud']):
        flats['CG%02d' % j] = booster('CG%02d' % j, b)
    cfg = m['cfg']
    add('cfg.w_temp', cfg['w_temp'], 'f')
    add('cfg.w_rhp', [cfg['w_rhp']], 'f')
    add('cfg.thresholds', [cfg['precip_label'], cfg['day_precip_label']], 'f')
    add('cfg.pop_model_weight', cfg['pop_model_weight'], 'f')
    add('cfg.gbm_targets', m['gbm_targets'], 'i')
    add('cfg.corr_matrix', RB.correction_matrix(cfg), 'f')
    add('pop_clim', m['pop_clim'], 'f')
    with gzip.GzipFile(path, 'wb', compresslevel=9, mtime=0) as f:
        f.write(MAGIC)
        f.write(struct.pack('<II', n_features, len(blocks)))
        for name, code, arr in blocks:
            nb = name.encode('ascii')
            f.write(struct.pack('<H', len(nb)) + nb + code.encode('ascii') + struct.pack('<I', arr.size))
            f.write(arr.tobytes())
    return flats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cutoff', default=None, help='only use labels before this date (default: all)')
    ap.add_argument('--out', default=str(OUT / 'weights.bin.gz'))
    ap.add_argument('--checks', type=int, default=400)
    ap.add_argument('--reuse', default=None, help='load a fitted model pickle instead of refitting')
    args = ap.parse_args()
    t0 = time.time()
    log = lambda s: print(f'[{time.time() - t0:5.0f}s] {s}', flush=True)  # noqa
    g, D, TG, XX = setup()
    train = D.before(args.cutoff) if args.cutoff else D.ok.copy()
    # also keep origins whose 96-hour labels are incomplete at the very end:
    # each sub-model uses whatever targets it has (fit() masks per target)
    log(f'training origins: {int(train.sum())} ({D.times[train][0]} .. {D.times[train][-1]})')
    import pickle
    if args.reuse:
        with open(args.reuse, 'rb') as f:
            m = pickle.load(f)
    else:
        m = RB.fit(D, TG, XX, train, log=log)
        with open(HERE / 'fitted_v4.pkl', 'wb') as f:
            pickle.dump(m, f)
    flats = write_model(args.out, m)
    log(f'wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.2f} MB)')

    # 1) flattened trees reproduce LightGBM
    rng = np.random.default_rng(0)
    idx = rng.choice(np.where(D.ok)[0], 3000, replace=False)
    X = XX[idx].astype(np.float32)
    worst = 0.0
    for j, b in enumerate(m['precip']):
        worst = max(worst, float(np.abs(predict_flat(flats['PG%02d' % j], X) - b.predict(X, raw_score=True)).max()))
    for j, b in enumerate(m['cloud']):
        worst = max(worst, float(np.abs(predict_flat(flats['CG%02d' % j], X) - b.predict(X, raw_score=True)).max()))
    log(f'flattened-tree max |difference| vs LightGBM raw scores: {worst:.2e}')

    # 2) stdlib runtime reproduces the NumPy pipeline
    sys.path.insert(0, str(OUT))
    import importlib
    fc = importlib.import_module('forecast')
    sf = importlib.import_module('station_features')
    model = fc.load_model(args.out)
    sample = sorted(random.Random(1).sample(list(np.where(D.ok)[0]), args.checks))
    # make sure every issue hour is covered
    for h in range(24):
        cand = np.where(D.ok & (D.hour == h))[0]
        sample.append(int(cand[-1]))
    mask = np.zeros(g.n, bool)
    mask[sample] = True
    ref = RB.predict(D, m, XX, mask)
    order = {int(i): k for k, i in enumerate(np.where(mask)[0])}
    diffs = dict(hourly=0, lows=0, highs=0, rh=0, pres=0, precip=0, cloud=0)
    tm = []
    for i in sorted(set(sample)):
        now = g.start + i * fc.ONE_HOUR
        hist = {}
        for L in (0, 1, 3, 6, 12, 24, 48, 72):
            j = i - L
            hist[now - L * fc.ONE_HOUR] = dict(time_lst=str(now - L * fc.ONE_HOUR), temperature_c=float(g.T[j]),
                                               humidity_pct=float(g.RH[j]), pressure_kpa=float(g.P[j]))
        t1 = time.perf_counter()
        pub = fc.forecast(list(hist.values()), model)
        tm.append(time.perf_counter() - t1)
        _, feats = sf.predictors(hist, now)
        out = fc.predict(feats, now, model)
        k = order[i]
        diffs['hourly'] = max(diffs['hourly'], max(abs(a - b) for a, b in zip(out['hourly'], ref['hourly'][k])))
        diffs['rh'] = max(diffs['rh'], max(abs(a - b) for a, b in zip(out['humidity'], ref['rh'][k])))
        diffs['pres'] = max(diffs['pres'], max(abs(a - b) for a, b in zip(out['pressure'], ref['pres'][k])))
        pr = out['precip_hourly'] + [out['precip_12h']] + out['precip_days']
        diffs['precip'] = max(diffs['precip'], max(abs(a - b) for a, b in zip(pr, ref['precip'][k])))
        cl = out['cloud_hourly'] + out['cloud_days']
        diffs['cloud'] = max(diffs['cloud'], float(np.abs(np.array(cl) - ref['cloud'][k]).max()))
        # published daily bounds (rounded to 0.1, visible-hours rule) vs reference
        for d, day in enumerate(pub['next_3_days']):
            diffs['lows'] = max(diffs['lows'], abs(day['min_temperature_c'] - ref['lows'][k][d]))
            diffs['highs'] = max(diffs['highs'], abs(day['max_temperature_c'] - ref['highs'][k][d]))
    log('runtime vs reference, max |difference|: ' + ', '.join(f'{k} {v:.2e}' for k, v in diffs.items() if v))
    log(f'runtime forecast time on this machine: median {1000 * np.median(tm):.1f} ms, max {1000 * max(tm):.1f} ms')

    # 3) example output
    ex_in = OUT / 'example_input.csv'
    with open(ex_in, encoding='utf-8-sig', newline='') as f:
        example = fc.forecast(csv.DictReader(f), model)
    (OUT / 'example_forecast.json').write_text(json.dumps(example, ensure_ascii=False, indent=2) + '\n',
                                                encoding='utf-8')
    log('example forecast written')
    summary = dict(trained_on=f'{D.times[train][0]} .. {D.times[train][-1]}', training_origins=int(train.sum()),
                   weights_mb=round(Path(args.out).stat().st_size / 1e6, 2),
                   max_runtime_difference={k: float(v) for k, v in diffs.items()},
                   runtime_ms_median=round(1000 * float(np.median(tm)), 1))
    (HERE / 'export_summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
