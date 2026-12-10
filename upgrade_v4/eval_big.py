"""Evaluate the big-data v4 recipe.

python eval_big.py valT   -> temperature-only check on two validation blocks
python eval_big.py test   -> v3 (as designed: 2023+ data) vs v4 on the rolling test year
python eval_big.py fresh  -> shipped v3 weights vs v4 (cutoff 2026-11-11) on 11 Nov - 9 Dec 2026
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from biggrid import BigGrid  # noqa: E402
from bench import Data, VAL_BLOCKS, TEST_BLOCKS, score, pooled, fit_v3, predict_v3  # noqa: E402
from targets import Targets  # noqa: E402
import recipe_big as RB  # noqa: E402

LABELS = np.array(['Possiblement dégagé', 'Partiellement nuageux', 'Nuageux'])


def setup():
    g = BigGrid()
    D = Data(g)
    TG = Targets(D)
    XX = np.concatenate([D.X3, RB.trend_feature(g.decimal_year).astype(np.float32)[:, None]], 1)
    return g, D, TG, XX


def extra_scores(D, TG, mask, p4, v3_curves=None):
    out = {}
    pp = p4['precip']
    names = [f'hour{h}' for h in range(1, 13)] + ['next12h', 'day1', 'day2', 'day3']
    months = (D.times.astype('datetime64[M]').astype(int) % 12) + 1
    for j, nm in enumerate(names):
        y = TG.precip[mask, j]
        ok = np.isfinite(y)
        if ok.sum() < 20 or y[ok].min() == y[ok].max():
            continue
        out[nm] = dict(rate=float(y[ok].mean()), brier=float(brier_score_loss(y[ok], pp[ok, j])),
                       auc=float(roc_auc_score(y[ok], pp[ok, j])))
    y = TG.precip[mask, :12]
    ok = np.isfinite(y)
    f, o = pp[:, :12][ok] >= RB.CFG['precip_label'], y[ok] == 1
    hits, fa, miss = (f & o).sum(), (f & ~o).sum(), (~f & o).sum()
    out['precip_label'] = dict(POD=float(hits / max(1, hits + miss)), FAR=float(fa / max(1, hits + fa)),
                               CSI=float(hits / max(1, hits + fa + miss)))
    yc = TG.cloud[mask, :12]
    okc = np.isfinite(yc)
    out['cloud_accuracy_1_12'] = float((p4['cloud'][:, :12].argmax(-1)[okc] == yc[okc]).mean())
    rh_t, p_t = TG.rhp[mask, :12], TG.rhp[mask, 12:]
    okr = np.isfinite(rh_t).all(1) & np.isfinite(p_t).all(1)
    out['humidity_mae_1_12'] = float(np.abs(p4['rh'][okr] - rh_t[okr]).mean())
    out['pressure_mae_1_12'] = float(np.abs(p4['pres'][okr] - p_t[okr]).mean())
    return out


def v3_rule_scores(D, TG, mask, curves):
    """Old humidity/pressure sky rule and humidity/pressure errors from v3 curves (n,96,3)."""
    rh = np.clip(curves[:, :12, 1], 0, 100)
    p = curves[:, :12, 2]
    base_p = D.X3[mask, 2]
    flag = (rh >= 85) & (p - base_p[:, None] <= -0.3)
    y = TG.precip[mask, :12]
    ok = np.isfinite(y)
    f, o = flag[ok], y[ok] == 1
    hits, fa, miss = (f & o).sum(), (f & ~o).sum(), (~f & o).sum()
    cls = np.where(rh >= 75, 2, np.where(rh >= 55, 1, 0))
    yc = TG.cloud[mask, :12]
    okc = np.isfinite(yc)
    rh_t, p_t = TG.rhp[mask, :12], TG.rhp[mask, 12:]
    okr = np.isfinite(rh_t).all(1) & np.isfinite(p_t).all(1)
    return dict(precip_label=dict(POD=float(hits / max(1, hits + miss)), FAR=float(fa / max(1, hits + fa)),
                                  CSI=float(hits / max(1, hits + fa + miss))),
                cloud_accuracy_1_12=float((cls[okc] == yc[okc]).mean()),
                humidity_mae_1_12=float(np.abs(rh[okr] - rh_t[okr]).mean()),
                pressure_mae_1_12=float(np.abs(p[okr] - p_t[okr]).mean()))


def shipped_v3(g, D, mask):
    """Run the shipped v3 runtime (pi/forecast.py + weights) on each origin."""
    sys.path.insert(0, str(HERE.parent / 'pi'))
    import importlib
    fc = importlib.import_module('forecast')
    sf = importlib.import_module('station_features')
    model = fc.load_model(HERE.parent / 'pi' / 'weights.bin.gz')
    idx = np.where(mask)[0]
    H, LO, HI, CUR = [], [], [], []
    for i in idx:
        now = g.start + i * fc.ONE_HOUR
        hist = {}
        for L in (0, 1, 3, 6, 12, 24, 48, 72):
            j = i - L
            hist[now - L * fc.ONE_HOUR] = dict(time_lst=str(now - L * fc.ONE_HOUR), temperature_c=float(g.T[j]),
                                               humidity_pct=float(g.RH[j]), pressure_kpa=float(g.P[j]))
        base, feats = sf.predictors(hist, now)
        numbers, lows, highs_curve = fc.predict(base, feats, model)
        out = fc.forecast(list(hist.values()), model)
        H.append([r[0] for r in numbers])
        CUR.append(numbers)
        LO.append([d['min_temperature_c'] for d in out['next_3_days']])
        HI.append([d['max_temperature_c'] for d in out['next_3_days']])
    return np.array(H), np.array(LO), np.array(HI), np.array(CUR)


def main():
    mode = sys.argv[1]
    g, D, TG, XX = setup()
    t0 = time.time()
    log = lambda s: print(f'[{time.time() - t0:5.0f}s] {s}', flush=True)  # noqa
    report = {}
    if mode == 'valT':
        cfg = dict(RB.CFG)
        res_r, res_b = [], []
        for lo, hi in (VAL_BLOCKS[0], VAL_BLOCKS[2]):
            tr = D.before(lo)
            te = D.block(lo, hi)
            m = RB.fit_temperature_only(D, TG, XX, tr, cfg, log)
            p = RB.predict_temperature_only(D, m, XX, te)
            res_b.append(score(D, te, p['hourly'], p['lows'], p['highs']))
            res_r.append(score(D, te, p['ridge_hourly'], p['ridge_lows'], p['ridge_highs']))
            log(f'block {lo} done')
        report = dict(ridge=pooled(res_r), ridge_plus_boost=pooled(res_b))
    elif mode == 'testT':
        r3, r4 = [], []
        for lo, hi in TEST_BLOCKS:
            te = D.block(lo, hi)
            keep = D.ok.copy()
            D.ok = keep & (D.times >= np.datetime64('2023-01-01', 'h'))
            m3 = fit_v3(D, lo)  # v3 as designed: its own 2023+ record
            D.ok = keep
            r3.append(score(D, te, *predict_v3(D, m3, te)))
            m4 = RB.fit_temperature_only(D, TG, XX, D.before(lo), log=log)
            p4 = RB.predict_temperature_only(D, m4, XX, te)
            r4.append(score(D, te, p4['hourly'], p4['lows'], p4['highs']))
            log(f'block {lo} done')
        report = dict(v3=pooled(r3), v4=pooled(r4), blocks_v3=r3, blocks_v4=r4)
    elif mode == 'test':
        r3, r4, ex, rule = [], [], [], []
        for lo, hi in TEST_BLOCKS:
            te = D.block(lo, hi)
            recent = D.times >= np.datetime64('2023-01-01', 'h')
            # v3 as designed: refit on 2023+ data before the cutoff
            D_recent_ok = D.ok.copy()
            D.ok = D_recent_ok & recent
            m3 = fit_v3(D, lo)
            D.ok = D_recent_ok
            h3, l3, u3 = predict_v3(D, m3, te)
            r3.append(score(D, te, h3, l3, u3))
            m4 = RB.fit(D, TG, XX, D.before(lo), log=log)
            p4 = RB.predict(D, m4, XX, te)
            r4.append(score(D, te, p4['hourly'], p4['lows'], p4['highs']))
            ex.append(extra_scores(D, TG, te, p4))
            log(f'block {lo} done')
        report = dict(v3=pooled(r3), v4=pooled(r4), v4_blocks_extra=ex)
    elif mode == 'fresh':
        cut = '2026-11-11'
        te = D.ok & (D.times >= np.datetime64(cut, 'h'))
        log(f'fresh origins: {te.sum()}')
        h3, l3, u3, cur3 = shipped_v3(g, D, te)
        r3 = score(D, te, h3, l3, u3)
        m4 = RB.fit(D, TG, XX, D.before(cut), log=log)
        p4 = RB.predict(D, m4, XX, te)
        r4 = score(D, te, p4['hourly'], p4['lows'], p4['highs'])
        report = dict(origins=int(te.sum()), v3_shipped=r3, v4=r4,
                      v4_extra=extra_scores(D, TG, te, p4), v3_rule=v3_rule_scores(D, TG, te, cur3))
    print(json.dumps(report, indent=1))
    (HERE / f'report_big_{mode}.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
