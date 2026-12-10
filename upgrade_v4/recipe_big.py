"""v4 recipe for the 1953-2026 archive.

Inputs : the 124 v3 predictors + one climate-trend term (decades since 2000).
Temperature : ridge (24 issue-hour models blended with one pooled model)
              + gradient-boosted corrections for hours 1-36 and day-1 low/high.
Humidity/pressure (12 h) : ridge, same structure.
Precipitation (16 targets) and clouds (15 targets) : gradient-boosted classifiers.
"""
import warnings

import lightgbm as lgb
import numpy as np

from bench import ridge_fit, ridge_apply, daily_from

warnings.filterwarnings('ignore')

ANCHORS = (1, 2, 3, 4, 6, 9, 12, 15, 18, 21, 24, 30, 36)
CFG = dict(L_lam=0.01, S_lam=0.1, S_half=3,
           w_temp=np.r_[0.5, 0.75, np.ones(14), np.full(20, 0.75), np.full(60, 0.5),
                        [0.75, 0.5, 0.5, 0.5, 0.5, 0.5]],
           w_rhp=0.75,
           gbm_reg=dict(objective='huber', alpha=2.0, learning_rate=0.05, num_leaves=31,
                        min_data_in_leaf=500, feature_fraction=0.7, bagging_fraction=0.8,
                        bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=2, seed=1),
           gbm_reg_rounds=400, gbm_stride=3, corr_full=36, corr_zero=48,
           gbm_cls=dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500,
                        feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                        verbose=-1, num_threads=2, seed=1),
           gbm_cls_rounds=300, cls_stride=4, cloud_since='1980-01-01',
           cloud_params=dict(learning_rate=0.1, num_leaves=15), cloud_rounds=120,
           precip_label=0.35, day_precip_label=0.60, pop_model_weight=(1.0, 0.5, 0.5))


def trend_feature(decimal_year):
    return ((np.asarray(decimal_year) - 2000.0) / 10.0)


def correction_matrix(cfg=CFG):
    """(n_anchor_targets) -> (96 hours) linear map for the boosted corrections."""
    M = np.zeros((96, len(ANCHORS)))
    a = np.array(ANCHORS)
    for h in range(1, 97):
        if h <= cfg['corr_full']:
            j = np.searchsorted(a, h)
            if a[j] == h:
                M[h - 1, j] = 1
            else:
                lo, hi = a[j - 1], a[j]
                M[h - 1, j - 1] = (hi - h) / (hi - lo)
                M[h - 1, j] = (h - lo) / (hi - lo)
        elif h < cfg['corr_zero']:
            M[h - 1, -1] = (cfg['corr_zero'] - h) / (cfg['corr_zero'] - cfg['corr_full'])
    return M


def ridge32(X, y, lam):
    """Ridge fit whose parameters are stored as float32 (exactly what the Pi loads)."""
    mean, scale, W, b = ridge_fit(X, y, lam)
    return (mean.astype(np.float32), scale.astype(np.float32), W.astype(np.float32), b.astype(np.float32))


def ridge_exact(x, p):
    """Standardise in float32 (as the runtime does), then a float64 dot product."""
    mean, scale, W, b = p
    z = (np.asarray(x, np.float32) - mean) / scale
    return z.astype(np.float64) @ W.astype(np.float64) + b.astype(np.float64)


def _perhour(X, y, tr, lam, half, hours):
    return [ridge32(X[tr & (((hours - h0 + half) % 24) <= 2 * half)],
                    y[tr & (((hours - h0 + half) % 24) <= 2 * half)], lam) for h0 in range(24)]


def _ridge_blend(X, hours, L, S, w):
    out = ridge_exact(X, L)
    by = np.zeros_like(out)
    for h0 in range(24):
        idx = hours == h0
        if idx.any():
            by[idx] = ridge_exact(X[idx], S[h0])
    w = np.asarray(w, np.float32).astype(np.float64)  # stored as float32
    return w * by + (1 - w) * out


def _gbm_input(X, value):
    """Booster inputs are all float32 so float32 thresholds split them exactly."""
    return np.column_stack([np.asarray(X, np.float32), np.asarray(value, np.float32)])


def fit(D, TG, XX, train_mask, cfg=CFG, log=print):
    hours = D.hour
    n = len(hours)
    tr = train_mask & np.isfinite(XX).all(1)
    trT = tr & np.isfinite(TG.temp).all(1)
    trR = tr & np.isfinite(TG.rhp).all(1)
    m = dict(cfg=cfg)
    m['T_L'] = ridge32(XX[trT], TG.temp[trT], cfg['L_lam'])
    m['T_S'] = _perhour(XX, TG.temp, trT, cfg['S_lam'], cfg['S_half'], hours)
    m['R_L'] = ridge32(XX[trR], TG.rhp[trR], cfg['L_lam'])
    m['R_S'] = _perhour(XX, TG.rhp, trR, cfg['S_lam'], cfg['S_half'], hours)
    log('  ridge done')
    # boosted temperature corrections
    sub = trT & (np.arange(n) % cfg['gbm_stride'] == 0)
    base = _ridge_blend(XX[sub], hours[sub], m['T_L'], m['T_S'], cfg['w_temp'])
    targets = [h - 1 for h in ANCHORS] + [96, 99]
    m['gbm_targets'] = targets
    m['T_G'] = []
    for c in targets:
        F = _gbm_input(XX[sub], base[:, c])
        m['T_G'].append(lgb.train(cfg['gbm_reg'], lgb.Dataset(F, TG.temp[sub, c] - base[:, c]),
                                  cfg['gbm_reg_rounds']))
    log('  temperature boosters done')
    # precipitation and clouds
    subc = tr & (np.arange(n) % cfg['cls_stride'] == 0)
    m['precip'] = []
    for j in range(16):
        y = TG.precip[:, j]
        ok = subc & np.isfinite(y)
        m['precip'].append(lgb.train(cfg['gbm_cls'], lgb.Dataset(XX[ok], y[ok]), cfg['gbm_cls_rounds']))
    since = D.times >= np.datetime64(cfg['cloud_since'], 'h')
    pc = dict(cfg['gbm_cls'], objective='multiclass', num_class=3, **cfg['cloud_params'])
    m['cloud'] = []
    for j in range(15):
        y = TG.cloud[:, j]
        ok = subc & since & np.isfinite(y)
        m['cloud'].append(lgb.train(pc, lgb.Dataset(XX[ok], y[ok].astype(int)), cfg['cloud_rounds']))
    log('  classifiers done')
    # monthly base rate of precipitation during a calendar day (forecast-day month)
    tmon = ((D.times + np.timedelta64(24, 'h')).astype('datetime64[M]').astype(int) % 12) + 1
    y = TG.precip[:, 13]
    ok = tr & np.isfinite(y)
    m['pop_clim'] = np.array([y[ok & (tmon == k)].mean() for k in range(1, 13)])
    return m


def predict(D, m, XX, mask):
    cfg = m['cfg']
    X, hours = XX[mask], D.hour[mask]
    T = _ridge_blend(X, hours, m['T_L'], m['T_S'], cfg['w_temp'])
    corr = np.stack([b.predict(_gbm_input(X, T[:, c])) for b, c in zip(m['T_G'], m['gbm_targets'])], 1)
    Tc = T.copy()
    Tc[:, :96] += corr[:, :len(ANCHORS)] @ correction_matrix(cfg).astype(np.float32).astype(np.float64).T
    Tc[:, 96] += corr[:, -2]
    Tc[:, 99] += corr[:, -1]
    hourly = Tc[:, :96]
    lows, highs = daily_from(hourly, Tc[:, 96:99], hourly, hours, highs_direct=Tc[:, 99:102])
    R = _ridge_blend(X, hours, m['R_L'], m['R_S'], cfg['w_rhp'])
    pp = np.stack([b.predict(X) for b in m['precip']], 1)
    stamps = D.times[mask]
    for d in range(3):
        a = cfg['pop_model_weight'][d]
        if a < 1:
            mon = ((stamps + np.timedelta64(24 * (d + 1), 'h')).astype('datetime64[M]').astype(int) % 12) + 1
            pp[:, 13 + d] = a * pp[:, 13 + d] + (1 - a) * m['pop_clim'][mon - 1]
    cp = np.stack([b.predict(X) for b in m['cloud']], 1)
    return dict(hourly=hourly, lows=lows, highs=highs, rh=np.clip(R[:, :12], 0, 100), pres=R[:, 12:],
                precip=pp, cloud=cp, ridge_hourly=T[:, :96])


def fit_temperature_only(D, TG, XX, train_mask, cfg=CFG, log=print):
    hours = D.hour
    tr = train_mask & np.isfinite(XX).all(1) & np.isfinite(TG.temp).all(1)
    m = dict(cfg=cfg)
    m['T_L'] = ridge32(XX[tr], TG.temp[tr], cfg['L_lam'])
    m['T_S'] = _perhour(XX, TG.temp, tr, cfg['S_lam'], cfg['S_half'], hours)
    sub = tr & (np.arange(len(hours)) % cfg['gbm_stride'] == 0)
    base = _ridge_blend(XX[sub], hours[sub], m['T_L'], m['T_S'], cfg['w_temp'])
    m['gbm_targets'] = [h - 1 for h in ANCHORS] + [96, 99]
    m['T_G'] = [lgb.train(cfg['gbm_reg'], lgb.Dataset(_gbm_input(XX[sub], base[:, c]),
                                                      TG.temp[sub, c] - base[:, c]), cfg['gbm_reg_rounds'])
                for c in m['gbm_targets']]
    log('  temperature fit done')
    return m


def predict_temperature_only(D, m, XX, mask):
    cfg = m['cfg']
    X, hours = XX[mask], D.hour[mask]
    T = _ridge_blend(X, hours, m['T_L'], m['T_S'], cfg['w_temp'])
    corr = np.stack([b.predict(_gbm_input(X, T[:, c])) for b, c in zip(m['T_G'], m['gbm_targets'])], 1)
    Tc = T.copy()
    Tc[:, :96] += corr[:, :len(ANCHORS)] @ correction_matrix(cfg).astype(np.float32).astype(np.float64).T
    Tc[:, 96] += corr[:, -2]
    Tc[:, 99] += corr[:, -1]
    lows, highs = daily_from(Tc[:, :96], Tc[:, 96:99], Tc[:, :96], hours, highs_direct=Tc[:, 99:102])
    rl, rh = daily_from(T[:, :96], T[:, 96:99], T[:, :96], hours, highs_direct=T[:, 99:102])
    return dict(hourly=Tc[:, :96], lows=lows, highs=highs, ridge_hourly=T[:, :96], ridge_lows=rl, ridge_highs=rh)
