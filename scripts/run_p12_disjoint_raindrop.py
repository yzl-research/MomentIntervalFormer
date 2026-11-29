# -*- coding: utf-8 -*-
"""Patient-disjoint P12 5-fold CV runner for Raindrop-Full (bs=32, 20 epochs)."""

import argparse
import os
import sys

import numpy as np
from scipy.stats import ttest_rel
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from moment_interval_former import (
    MomentIntervalFormer,
    RaindropFullModel,
    count_params,
    save_json,
    seed_everything,
    summarize_folds,
    train_one_fold,
)
from moment_interval_former.data import load_p12_disjoint

OURS9D_DISJOINT_REF = {
    "raw1": [85.2508, 86.2450, 85.4685, 86.2436, 85.7244],
    "raw2": [51.8854, 57.7521, 51.4046, 53.5048, 55.8152],
}


def paired_vs_ours9d(raw1, raw2):
    ref1 = np.array(OURS9D_DISJOINT_REF["raw1"], dtype=np.float64)
    ref2 = np.array(OURS9D_DISJOINT_REF["raw2"], dtype=np.float64)
    d1 = ref1 - np.array(raw1, dtype=np.float64)
    d2 = ref2 - np.array(raw2, dtype=np.float64)
    return {
        "delta_auroc": round(float(d1.mean()), 4),
        "pt_auroc": round(float(ttest_rel(ref1, raw1).pvalue), 6),
        "d_auroc": round(float(d1.mean() / max(d1.std(ddof=1), 1e-12)), 2),
        "delta_auprc": round(float(d2.mean()), 4),
        "pt_auprc": round(float(ttest_rel(ref2, raw2).pvalue), 6),
        "d_auprc": round(float(d2.mean() / max(d2.std(ddof=1), 1e-12)), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Run patient-disjoint P12 5-fold CV for Raindrop-Full.")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--out_dir", type=str, default="./results")
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    out_path = os.path.join(args.out_dir, "p12_disjoint_raindrop.json")
    summary = {"gpu": gpu_name, "fold1_parity_check": {}, "folds": [], "disjoint_p12_raindrop": {}}
    save_json(out_path, summary)

    tr, va, te, di, ds = load_p12_disjoint(1, data_root=args.data_root)
    seed_everything(43)
    m_chk = MomentIntervalFormer(di, ds, 1, mom_dim=9, use_gate=True, use_chan_attn=True).to(dev)
    _, t1, t2, sec, _, _ = train_one_fold(m_chk, tr, va, te, dev, num_classes=1, epochs=20, bs=128)
    summary["fold1_parity_check"] = {
        "auroc": round(float(t1), 4),
        "ref_auroc": 85.2508,
        "diff_auroc": round(float(t1 - 85.2508), 4),
        "auprc": round(float(t2), 4),
        "ref_auprc": 51.8854,
        "diff_auprc": round(float(t2 - 51.8854), 4),
        "sec": round(sec, 1),
    }
    save_json(out_path, summary)

    m1_l, m2_l, t_l = [], [], []
    n_params = None
    for sp in range(1, 6):
        tr, va, te, di, ds = load_p12_disjoint(sp, data_root=args.data_root)
        seed_everything(42 + sp)
        mdl = RaindropFullModel(di, ds, 1).to(dev)
        if n_params is None:
            n_params = count_params(mdl)
        bv, t1, t2, sec, _, _ = train_one_fold(mdl, tr, va, te, dev, num_classes=1, epochs=20, bs=32, lr=1e-3)
        m1_l.append(t1)
        m2_l.append(t2)
        t_l.append(sec)
        summary["folds"].append(
            {
                "fold": sp,
                "seed": 42 + sp,
                "val_auroc": round(float(bv), 4),
                "auroc": round(float(t1), 4),
                "auprc": round(float(t2), 4),
                "sec": round(sec, 1),
            }
        )
        save_json(out_path, summary)
        print(f"  [Disjoint P12 | Raindrop-Full | F{sp}/5] Val={bv:.2f}% AUROC={t1:.4f}% AUPRC={t2:.4f}% ({sec:.1f}s)", flush=True)

    res = summarize_folds(m1_l, m2_l)
    res["params"] = n_params
    res["sec_per_fold"] = round(float(np.mean(t_l)), 1)
    res["vs_ours9d"] = paired_vs_ours9d(m1_l, m2_l)
    summary["disjoint_p12_raindrop"] = res
    save_json(out_path, summary)
    print(f"Saved summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
