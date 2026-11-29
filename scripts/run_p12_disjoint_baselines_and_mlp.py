# -*- coding: utf-8 -*-
"""Patient-disjoint P12 baseline extensions and matched 9-D Moment-MLP ablations."""

import argparse
import os
import sys

import numpy as np
from scipy.stats import ttest_rel
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from moment_interval_former import (
    MomentIntervalFormer,
    WarpformerFullModel,
    count_params,
    eval_preds,
    save_json,
    seed_everything,
    summarize_folds,
    tPatchGNNFullModel,
    train_one_fold,
)
from moment_interval_former.data import drop_sensors_exact, load_p12_disjoint, load_p12_official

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
    parser = argparse.ArgumentParser(description="Run patient-disjoint P12 baselines and matched 9-D MLP ablations.")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--out_dir", type=str, default="./results")
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    out_path = os.path.join(args.out_dir, "p12_disjoint_baselines_and_mlp.json")
    summary = {
        "gpu": gpu_name,
        "fold1_parity_check": {},
        "official_p12_mlp_9d": {},
        "disjoint_p12_mlp_9d": {},
        "disjoint_p12_baselines": {},
    }
    save_json(out_path, summary)

    print("=== P12 Patient-Disjoint Fold-1 Parity Check (Ours-9D) ===", flush=True)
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

    print("\n=== Matched 9-D Moment-MLP + Sensor Dropout (Official P12 5-Split) ===", flush=True)
    mlp_specs = [
        ("Moment-MLP-9D-NoGate", lambda d_i, d_s: MomentIntervalFormer(d_i, d_s, 1, mom_dim=9, use_gate=False, use_chan_attn=False)),
        ("Moment-MLP-9D-Gated", lambda d_i, d_s: MomentIntervalFormer(d_i, d_s, 1, mom_dim=9, use_gate=True, use_chan_attn=False)),
    ]
    drop_rates = [0.0, 0.1, 0.3, 0.5]
    for mname, fn in mlp_specs:
        m1_l, m2_l, t_l = [], [], []
        drop_raw = {dr: ([], []) for dr in drop_rates}
        n_params = None
        for sp in range(1, 6):
            tr, va, te, di, ds = load_p12_official(sp, data_root=args.data_root)
            xte, mte, tte, ste, yte = te
            seed_everything(42 + sp)
            mdl = fn(di, ds).to(dev)
            if n_params is None:
                n_params = count_params(mdl)
            bv, t1, t2, sec, _, _ = train_one_fold(mdl, tr, va, te, dev, num_classes=1, epochs=20, bs=128)
            m1_l.append(t1)
            m2_l.append(t2)
            t_l.append(sec)
            for dr in drop_rates:
                if dr == 0.0:
                    da, dp = t1, t2
                else:
                    xd, md = drop_sensors_exact(xte, mte, dr, seed=100 + sp)
                    d_ld = DataLoader(
                        TensorDataset(
                            torch.from_numpy(xd),
                            torch.from_numpy(md),
                            torch.from_numpy(tte),
                            torch.from_numpy(ste),
                            torch.from_numpy(yte),
                        ),
                        batch_size=256,
                        shuffle=False,
                    )
                    da, dp, _, _ = eval_preds(mdl, d_ld, dev, 1)
                drop_raw[dr][0].append(da)
                drop_raw[dr][1].append(dp)
            print(f"  [Official | {mname:20s} | S{sp}/5] Val={bv:.2f}% AUROC={t1:.4f}% AUPRC={t2:.4f}% ({sec:.1f}s)", flush=True)
        res = summarize_folds(m1_l, m2_l)
        res["params"] = n_params
        res["sec_per_fold"] = round(float(np.mean(t_l)), 1)
        res["dropout"] = {}
        for dr in drop_rates:
            key = str(int(dr * 100))
            al, pl = drop_raw[dr]
            res["dropout"][key] = {
                "raw1": [round(float(x), 4) for x in al],
                "raw2": [round(float(x), 4) for x in pl],
                "m1": round(float(np.mean(al)), 2),
                "s1": round(float(np.std(al, ddof=1)), 2),
                "m2": round(float(np.mean(pl)), 2),
                "s2": round(float(np.std(pl, ddof=1)), 2),
            }
        summary["official_p12_mlp_9d"][mname] = res
        save_json(out_path, summary)

    print("\n=== Matched 9-D Moment-MLP (Patient-Disjoint P12 5-Fold) ===", flush=True)
    for mname, fn in mlp_specs:
        m1_l, m2_l, t_l = [], [], []
        n_params = None
        for sp in range(1, 6):
            tr, va, te, di, ds = load_p12_disjoint(sp, data_root=args.data_root)
            seed_everything(42 + sp)
            mdl = fn(di, ds).to(dev)
            if n_params is None:
                n_params = count_params(mdl)
            bv, t1, t2, sec, _, _ = train_one_fold(mdl, tr, va, te, dev, num_classes=1, epochs=20, bs=128)
            m1_l.append(t1)
            m2_l.append(t2)
            t_l.append(sec)
        res = summarize_folds(m1_l, m2_l)
        res["params"] = n_params
        res["sec_per_fold"] = round(float(np.mean(t_l)), 1)
        res["vs_ours9d"] = paired_vs_ours9d(m1_l, m2_l)
        summary["disjoint_p12_mlp_9d"][mname] = res
        save_json(out_path, summary)

    print("\n=== t-PatchGNN-Full & Warpformer-Full (Patient-Disjoint P12 5-Fold) ===", flush=True)
    for mname, fn in [
        ("t-PatchGNN-Full", lambda d_i, d_s: tPatchGNNFullModel(d_i, d_s, 1)),
        ("Warpformer-Full", lambda d_i, d_s: WarpformerFullModel(d_i, d_s, 1)),
    ]:
        m1_l, m2_l, t_l = [], [], []
        n_params = None
        for sp in range(1, 6):
            tr, va, te, di, ds = load_p12_disjoint(sp, data_root=args.data_root)
            seed_everything(42 + sp)
            mdl = fn(di, ds).to(dev)
            if n_params is None:
                n_params = count_params(mdl)
            bv, t1, t2, sec, _, _ = train_one_fold(mdl, tr, va, te, dev, num_classes=1, epochs=20, bs=128)
            m1_l.append(t1)
            m2_l.append(t2)
            t_l.append(sec)
        res = summarize_folds(m1_l, m2_l)
        res["params"] = n_params
        res["sec_per_fold"] = round(float(np.mean(t_l)), 1)
        res["vs_ours9d"] = paired_vs_ours9d(m1_l, m2_l)
        summary["disjoint_p12_baselines"][mname] = res
        save_json(out_path, summary)

    print(f"Saved summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
