"""Run the LeadWeaver experiments (Sec. IV) and write CSVs to results/.

    python experiments/run_all.py --epochs 40            # paper protocol
    python experiments/run_all.py --epochs 6 --quick     # reduced run used for results/ in this repo
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from leadweaver import data as D                       # noqa: E402
from leadweaver.models import build_model, n_params    # noqa: E402
from leadweaver.robustness import (SUBSETS, add_baseline_wander, add_noise,  # noqa: E402
                                   random_removal, subset_mask)
from leadweaver.train import metrics, predict, train_model  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
BEAT_BASELINES = ["early_cnn", "late_cnn", "resnet1d", "cnn_bilstm", "multibranch"]
GRAPH_VARIANTS = ["identity", "uniform", "gcn_phys", "cheb_learned", "cheb_only", "gat_only"]


def log(*a):
    print(*a, flush=True)


def cached(name, fn):
    p = os.path.join(OUT, f"cache_{name}.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    v = fn()
    pickle.dump(v, open(p, "wb"))
    return v


def fit(name, train, epochs, record=False, seed=0, **kw):
    torch.manual_seed(seed)
    n_rr = train[2].shape[1]
    model = build_model(name, n_rr=n_rr, record=record)
    log(f"  training {name} ({n_params(model):,} params, {len(train[0])} samples)")
    _, secs = train_model(model, train, epochs=epochs, seed=seed, log=log, **kw)
    return model, secs


def evaluate(model, test, mask=None, X=None):
    Xt, Mt, Rt, Yt = test
    p = predict(model, Xt if X is None else X, Mt if mask is None else mask, Rt)
    return metrics(Yt, p)


def robustness_rows(model, test, fs, label):
    X, M, R, Y = test
    rows = []
    for sub, leads in SUBSETS.items():
        rows.append({"model": label, "test": f"subset {sub}", **evaluate(model, test, subset_mask(M, leads))})
    for k in (2, 4, 6, 8, 10):
        rows.append({"model": label, "test": f"remove {k} random", **evaluate(model, test, random_removal(M, k, seed=k))})
    for snr in (0, -10):
        rows.append({"model": label, "test": f"noise {snr} dB on 1/3 leads",
                     **evaluate(model, test, X=add_noise(X, M, snr, seed=1))})
    rows.append({"model": label, "test": "baseline wander 0.4 Hz on 1/3 leads",
                 **evaluate(model, test, X=add_baseline_wander(X, M, 2.0, fs, seed=2))})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--quick", action="store_true", help="fewer baselines/variants")
    ap.add_argument("--skip", default="", help="comma list of: incart,mitdb,ptbxl")
    ap.add_argument("--incart-seconds", type=float, default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    skip = set(a.skip.split(","))
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    meta = {"epochs": a.epochs, "quick": a.quick, "started": time.strftime("%Y-%m-%d %H:%M")}

    if "incart" not in skip:
        log("== INCART (12-lead beats, I01-I52 train / I53-I75 test)")
        tr, te = cached("incart", lambda: D.load_incart(max_seconds=a.incart_seconds))
        meta["incart"] = {"train": int(len(tr[0])), "test": int(len(te[0])),
                          "train_abnormal": float(tr[3].mean()), "test_abnormal": float(te[3].mean())}
        log("  ", meta["incart"])
        main_rows, rob_rows, abl_rows = [], [], []
        lw, secs = fit("leadweaver", tr, a.epochs)
        torch.save(lw.state_dict(), os.path.join(OUT, "leadweaver_incart.pt"))
        main_rows.append({"model": "LeadWeaver", "params": n_params(lw), "train_s": secs, **evaluate(lw, te)})
        rob_rows += robustness_rows(lw, te, D.FS_OUT, "LeadWeaver")
        names = BEAT_BASELINES if not a.quick else ["early_cnn", "late_cnn", "resnet1d"]
        for nm in names:
            m, secs = fit(nm, tr, a.epochs)
            main_rows.append({"model": nm, "params": n_params(m), "train_s": secs, **evaluate(m, te)})
            rob_rows += robustness_rows(m, te, D.FS_OUT, nm)
        variants = GRAPH_VARIANTS if not a.quick else ["identity", "gcn_phys", "cheb_only", "gat_only"]
        for nm in variants:
            m, _ = fit(nm, tr, a.epochs)
            abl_rows.append({"variant": f"graph: {nm}", **evaluate(m, te),
                             "AUROC_limb6": evaluate(m, te, subset_mask(te[1], SUBSETS["limb6"]))["AUROC"],
                             "AUROC_II": evaluate(m, te, subset_mask(te[1], SUBSETS["II"]))["AUROC"]})
        for lab, kw in [("no lead dropout", {"lead_dropout": False}),
                        ("no consistency term", {"consistency": False}),
                        ("no noise augmentation", {"noise": False})]:
            m, _ = fit("leadweaver", tr, a.epochs, **kw)
            abl_rows.append({"variant": lab, **evaluate(m, te),
                             "AUROC_limb6": evaluate(m, te, subset_mask(te[1], SUBSETS["limb6"]))["AUROC"],
                             "AUROC_II": evaluate(m, te, subset_mask(te[1], SUBSETS["II"]))["AUROC"]})
        full = {"variant": "LeadWeaver (full)", **evaluate(lw, te),
                "AUROC_limb6": evaluate(lw, te, subset_mask(te[1], SUBSETS["limb6"]))["AUROC"],
                "AUROC_II": evaluate(lw, te, subset_mask(te[1], SUBSETS["II"]))["AUROC"]}
        abl_rows.insert(0, full)
        pd.DataFrame(main_rows).to_csv(os.path.join(OUT, "table_incart_main.csv"), index=False)
        pd.DataFrame(rob_rows).to_csv(os.path.join(OUT, "table_incart_robustness.csv"), index=False)
        pd.DataFrame(abl_rows).to_csv(os.path.join(OUT, "table_ablation.csv"), index=False)
        # learned adjacency for the figure
        with torch.no_grad():
            np.save(os.path.join(OUT, "learned_adjacency.npy"), lw.adj().cpu().numpy())

    if "mitdb" not in skip:
        log("== MIT-BIH (2-lead, DS1 -> DS2, inter-patient)")
        tr, te = cached("mitdb", D.load_mitdb)
        meta["mitdb"] = {"train": int(len(tr[0])), "test": int(len(te[0]))}
        rows = []
        for nm in ["leadweaver", "early_cnn", "resnet1d"]:
            m, secs = fit(nm, tr, a.epochs)
            rows.append({"model": nm, "setting": "DS1->DS2", **evaluate(m, te)})
        lw_path = os.path.join(OUT, "leadweaver_incart.pt")
        if os.path.exists(lw_path):
            lw = build_model("leadweaver")
            lw.load_state_dict(torch.load(lw_path))
            rows.append({"model": "leadweaver", "setting": "zero-shot INCART->DS2", **evaluate(lw, te)})
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "table_mitdb.csv"), index=False)

    if "ptbxl" not in skip:
        log("== PTB-XL (first 5000 ids, 10 s records at 100 Hz, normal vs abnormal)")
        tr, te = cached("ptbxl", D.load_ptbxl)
        meta["ptbxl"] = {"train": int(len(tr[0])), "test": int(len(te[0])),
                         "test_abnormal": float(te[3].mean())}
        rows = []
        for nm in ["leadweaver", "early_cnn", "resnet1d"]:
            m, secs = fit(nm, tr, a.epochs, record=True)
            r = {"model": nm, "test": "12 leads", **evaluate(m, te)}
            rows.append(r)
            for sub in ("limb6", "I,II,V2", "I"):
                rows.append({"model": nm, "test": f"subset {sub}",
                             **evaluate(m, te, subset_mask(te[1], SUBSETS[sub]))})
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "table_ptbxl.csv"), index=False)

    meta["finished"] = time.strftime("%Y-%m-%d %H:%M")
    json.dump(meta, open(os.path.join(OUT, "run_meta.json"), "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
