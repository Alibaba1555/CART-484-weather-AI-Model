"""Load the 1953-2026 Dorval hourly archive (ECCC stations 5415 + 51157) into dense arrays."""
import csv
import io
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / 'data' / 'CART484-Montreal-hourly-1949-2026.zip'
CACHE = ROOT / 'data' / 'hourly_1953_2026.npz'
START = datetime(1953, 1, 1)


def num(v):
    v = (v or '').strip()
    if v in ('', 'NA', 'N/A', 'M'):
        return np.nan
    return float(v)


def build_cache(zip_path=ZIP, cache=CACHE):
    with zipfile.ZipFile(zip_path) as z:
        names = sorted(n for n in z.namelist() if n.startswith('raw/') and n.endswith('.csv'))
        last = names[-1][4:11]
        end = datetime(int(last[:4]), int(last[5:7]), 1)
        end = (end.replace(day=28) + timedelta(days=4)).replace(day=1)  # first day of next month
        n = int((end - START).total_seconds() // 3600)
        T, RH, P = (np.full(n, np.nan, dtype=np.float32) for _ in range(3))
        W = np.empty(n, dtype=object)
        W[:] = None
        clim_id = np.zeros(n, dtype=np.int8)  # 1 old station, 2 new station
        for name in names:
            text = z.read(name).decode('utf-8-sig')
            for r in csv.DictReader(io.StringIO(text)):
                t = datetime.fromisoformat(r['Date/Time (LST)'])
                i = int((t - START).total_seconds() // 3600)
                T[i], RH[i], P[i] = num(r['Temp (°C)']), num(r['Rel Hum (%)']), num(r['Stn Press (kPa)'])
                W[i] = (r.get('Weather') or '').strip()
                clim_id[i] = 1 if r['Climate ID'] == '7025250' else 2
    np.savez_compressed(cache, T=T, RH=RH, P=P, W=W.astype(str), clim_id=clim_id,
                        start=np.array([START.isoformat()]))
    return cache


def load(cache=CACHE):
    if not Path(cache).exists():
        build_cache()
    d = np.load(cache, allow_pickle=False)
    return d
