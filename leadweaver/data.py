"""Dataset preparation for INCART, MIT-BIH and PTB-XL (Sec. IV-A).

Raw files are fetched by scripts/download_data.py from the PhysioNet open-data
mirror on AWS (physionet-open.s3.amazonaws.com). Records are NOT redistributed.
"""
import ast
import os

import numpy as np
import pandas as pd
from scipy import signal

from .graph import LEADS

DATA = os.environ.get("LEADWEAVER_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))
FS_OUT = 128
PRE, POST = 0.375, 0.625
NORMAL = set("NLRej")
ABNORMAL = set("AaJSVEF")
MITDB_DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208,
             209, 215, 220, 223, 230]
MITDB_DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222,
             228, 231, 232, 233, 234]
MITDB_MAP = {"MLII": "II", "V1": "V1", "V2": "V2", "V4": "V4", "V5": "V5"}
INCART_MAP = {"avr": "aVR", "avl": "aVL", "avf": "aVF"}


def bandpass(x, fs, lo=0.5, hi=40.0):
    hi = min(hi, 0.45 * fs)
    b, a = signal.butter(2, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return signal.filtfilt(b, a, x, axis=0)


def _zscore(x, axis=0):
    s = x.std(axis=axis, keepdims=True)
    return (x - x.mean(axis=axis, keepdims=True)) / np.where(s > 0, s, 1)


def beats_from_record(path, lead_map=None, cap=250, seed=0, max_seconds=None):
    """Extract labelled 1-s beat windows around annotated R peaks of one WFDB record.

    Returns X (B, 12, 128), m (12,), r (B, 3), y (B,), lead availability mask.
    """
    import wfdb
    rec = wfdb.rdrecord(path, sampto=None if max_seconds is None else None)
    fs = rec.fs
    sig = np.nan_to_num(rec.p_signal)
    n_avail = sig.shape[0]
    if max_seconds is not None:
        n_avail = min(n_avail, int(max_seconds * fs))
        sig = sig[:n_avail]
    ann = wfdb.rdann(path, "atr")
    sym, samp = np.array(ann.symbol), np.asarray(ann.sample)
    sig = _zscore(bandpass(sig, fs))
    X12 = np.zeros((sig.shape[0], 12), np.float32)
    m = np.zeros(12, np.float32)
    for j, name in enumerate(rec.sig_name):
        nm = (lead_map or {}).get(name, (lead_map or {}).get(name.lower(), name))
        nm = INCART_MAP.get(nm.lower(), nm) if nm.lower() in INCART_MAP else nm
        if nm in LEADS:
            X12[:, LEADS.index(nm)] = sig[:, j]
            m[LEADS.index(nm)] = 1
    beat_mask = np.isin(sym, list(NORMAL | ABNORMAL))
    sym, samp = sym[beat_mask], samp[beat_mask]
    rr = np.diff(samp) / fs
    med = np.median(rr) if len(rr) else 1.0
    w0, w1 = int(PRE * fs), int(POST * fs)
    n_out = int(round((PRE + POST) * FS_OUT))
    rng = np.random.default_rng(seed)
    idx_n = [i for i in range(1, len(samp) - 1) if sym[i] in NORMAL]
    idx_a = [i for i in range(1, len(samp) - 1) if sym[i] in ABNORMAL]
    sel = []
    for idx in (idx_n, idx_a):
        idx = [i for i in idx if samp[i] - w0 >= 0 and samp[i] + w1 <= len(X12)]
        if len(idx) > cap:
            idx = list(rng.choice(idx, cap, replace=False))
        sel += idx
    sel = sorted(sel)
    if not sel:
        return None
    Xs, rs, ys = [], [], []
    for i in sel:
        seg = X12[samp[i] - w0:samp[i] + w1]
        seg = signal.resample(seg, n_out, axis=0).T
        Xs.append(seg)
        prev = (samp[i] - samp[i - 1]) / fs
        nxt = (samp[i + 1] - samp[i]) / fs
        rs.append([prev, nxt, prev / med])
        ys.append(1 if sym[i] in ABNORMAL else 0)
    return (np.asarray(Xs, np.float32), np.tile(m, (len(sel), 1)), np.asarray(rs, np.float32),
            np.asarray(ys, np.float32))


def _stack(parts):
    parts = [p for p in parts if p is not None]
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(4))


def load_incart(records=None, cap=250, max_seconds=None):
    root = os.path.join(DATA, "incartdb")
    records = records or [f"I{i:02d}" for i in range(1, 76)]
    train, test = [], []
    for r in records:
        if not os.path.exists(os.path.join(root, r + ".hea")):
            continue
        out = beats_from_record(os.path.join(root, r), cap=cap, max_seconds=max_seconds)
        (train if int(r[1:]) <= 52 else test).append(out)
    return _stack(train), _stack(test)


def load_mitdb(cap=300, max_seconds=None):
    root = os.path.join(DATA, "mitdb")
    def load(lst):
        return _stack([beats_from_record(os.path.join(root, str(r)), MITDB_MAP, cap=cap,
                                         max_seconds=max_seconds)
                       for r in lst if os.path.exists(os.path.join(root, f"{r}.hea"))])
    return load(MITDB_DS1), load(MITDB_DS2)


def load_ptbxl(n_first=5000):
    """Record-level normal (only NORM superclass) vs abnormal; folds 1-8 train, 9-10 test."""
    import wfdb
    root = os.path.join(DATA, "ptb-xl")
    db = pd.read_csv(os.path.join(root, "ptbxl_database.csv"), index_col="ecg_id")
    scp = pd.read_csv(os.path.join(root, "scp_statements.csv"), index_col=0)
    scp = scp[scp.diagnostic == 1]
    db = db.loc[db.index <= n_first]
    X, y, fold = [], [], []
    for ecg_id, row in db.iterrows():
        codes = ast.literal_eval(row.scp_codes)
        sup = {scp.loc[c, "diagnostic_class"] for c in codes if c in scp.index}
        if not sup:
            continue
        p = os.path.join(root, row.filename_lr)
        if not os.path.exists(p + ".hea"):
            continue
        rec = wfdb.rdrecord(p)
        sig = _zscore(bandpass(np.nan_to_num(rec.p_signal), rec.fs))
        order = [rec.sig_name.index(l if l in rec.sig_name else l.upper()) for l in
                 ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")]
        X.append(sig[:, order].T.astype(np.float32))
        y.append(0.0 if sup == {"NORM"} else 1.0)
        fold.append(row.strat_fold)
    X, y, fold = np.asarray(X), np.asarray(y, np.float32), np.asarray(fold)
    m = np.ones((len(X), 12), np.float32)
    r = np.zeros((len(X), 0), np.float32)
    tr, te = fold <= 8, fold >= 9
    return (X[tr], m[tr], r[tr], y[tr]), (X[te], m[te], r[te], y[te])
