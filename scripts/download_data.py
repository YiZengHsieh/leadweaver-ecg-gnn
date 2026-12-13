"""Download INCART, MIT-BIH and a PTB-XL subset from the PhysioNet open-data mirror on AWS.

    python scripts/download_data.py --incart all --mitdb --ptbxl 5000
    python scripts/download_data.py --incart-minutes 10   # only the first 10 min per INCART record

The databases are distributed by PhysioNet under their own licences
(ODC-By for INCART/MIT-BIH, CC-BY 4.0 for PTB-XL); they are not stored in this repository.
"""
import argparse
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

S3 = "https://physionet-open.s3.amazonaws.com/"


def fetch(url, dst, nbytes=None):
    if os.path.exists(dst):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for attempt in range(5):
        try:
            req = urllib.request.Request(url)
            if nbytes:
                req.add_header("Range", f"bytes=0-{nbytes - 1}")
            with urllib.request.urlopen(req, timeout=60) as r, open(dst + ".part", "wb") as f:
                f.write(r.read())
            os.replace(dst + ".part", dst)
            return
        except Exception:  # network hiccup: retry with back-off
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def incart(out, which, minutes):
    base = S3 + "incartdb/1.0.0/"
    recs = [f"I{i:02d}" for i in range(1, 76)] if which == "all" else which.split(",")
    for r in recs:
        fetch(base + r + ".hea", f"{out}/incartdb/{r}.hea")
        fetch(base + r + ".atr", f"{out}/incartdb/{r}.atr")
        nbytes = None if not minutes else int(minutes * 60 * 257) * 12 * 2   # format 16, 12 leads
        fetch(base + r + ".dat", f"{out}/incartdb/{r}.dat", nbytes)
        if minutes:  # make the header consistent with the truncated file
            p = f"{out}/incartdb/{r}.hea"
            lines = open(p).read().splitlines()
            f0 = lines[0].split()
            f0[3] = str(int(minutes * 60 * 257))
            lines[0] = " ".join(f0)
            open(p, "w").write("\n".join(lines) + "\n")
        print("incart", r)


def mitdb(out):
    base = S3 + "mitdb/1.0.0/"
    from leadweaver_data_lists import MITDB_ALL  # noqa
    for r in MITDB_ALL:
        for ext in ("hea", "dat", "atr"):
            fetch(f"{base}{r}.{ext}", f"{out}/mitdb/{r}.{ext}")
    print("mitdb done")


def ptbxl(out, n_first):
    import pandas as pd
    base = S3 + "ptb-xl/1.0.3/"
    for f in ("ptbxl_database.csv", "scp_statements.csv"):
        fetch(base + f, f"{out}/ptb-xl/{f}")
    db = pd.read_csv(f"{out}/ptb-xl/ptbxl_database.csv", index_col="ecg_id")
    names = db.loc[db.index <= n_first, "filename_lr"].tolist()

    def one(fn):
        for ext in ("hea", "dat"):
            fetch(f"{base}{fn}.{ext}", f"{out}/ptb-xl/{fn}.{ext}")
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(one, names))
    print("ptb-xl", len(names), "records")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--incart", default="all", help="'all', 'none' or comma list, e.g. I01,I53")
    ap.add_argument("--incart-minutes", type=float, default=0, help="0 = full 30-min records")
    ap.add_argument("--mitdb", action="store_true")
    ap.add_argument("--ptbxl", type=int, default=0, help="number of first ecg_ids (0 = skip)")
    a = ap.parse_args()
    if a.incart != "none":
        incart(a.out, a.incart, a.incart_minutes)
    if a.mitdb:
        mitdb(a.out)
    if a.ptbxl:
        ptbxl(a.out, a.ptbxl)
