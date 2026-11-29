# -*- coding: utf-8 -*-
"""Patient-disjoint P12 5-fold verification, PAM learning-rate probe, and two-seed PAM masking."""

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
    SeFTFullModel,
    WarpformerFullModel,
    tPatchGNNFullModel,
    save_json,
    seed_everything,
    summarize_folds,
    train_one_fold,
)
from moment_interval_former.data import build_pam_nooverlap, disjoint_5fold_indices, load_p12_disjoint, standardize_splits


def load_pam_disjoint(fold_1based, data_root="./data", mask_seed=42):
    x, m, t, y, _ = build_pam_nooverlap(
        pam_dir=os.path.join(data_root, "pamap2"),
        mask_seed=mask_seed,
        data_root=data_root,
    )
    s = np.zeros((len(y), 0), dtype=np.float32)
    itr, iva, ite = disjoint_5fold_indices(y, fold_1based)
    return standardize_splits(
        x[itr], m[itr], t[itr], s[itr], y[itr],
        x[iva], m[iva], t[iva], s[iva], y[iva],
        x[ite], m[ite], t[ite], s[ite], y[ite],
    )


def main():
    parser = argparse.ArgumentParser(description="Run patient-disjoint P12 and PAM verification checks.")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--out_dir", type=str, default="./results")
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = os.path.join(args.out_dir, "p12_disjoint_and_pam_checks.json")
    summary = {"p12_disjoint": {}, "lr_sensitivity_pam_f1": {}, "pam_mask_seeds": {}}

    print("=== Patient-Disjoint P12 5-Fold CV (V0, SeFT-Full, Ours-9D, Ours-14D) ===", flush=True)
    for mname, fn in [
        ("V0", lambda di, ds: MomentIntervalFormer(di, ds, 1, use_moments=False)),
        ("SeFT-Full", lambda di, ds: SeFTFullModel(di, ds, 1)),
        ("Ours-9D", lambda di, ds: MomentIntervalFormer(di, ds, 1, mom_dim=9, use_gate=True)),
        ("Ours-14D", lambda di, ds: MomentIntervalFormer(di, ds, 1, mom_dim=14, use_gate=True)),
    ]:
        m1_l, m2_l, t_l = [], [], []
        for sp in range(5):
            tr, va, te, di, ds = load_p12_disjoint(sp + 1, data_root=args.data_root)
            seed_everything(42 + sp + 1)
            mdl = fn(di, ds).to(dev)
            bv, t1, t2, sec, _, _ = train_one_fold(mdl, tr, va, te, dev, num_classes=1, epochs=20, bs=128)
            m1_l.append(t1)
            m2_l.append(t2)
            t_l.append(sec)
            print(f"  [Disjoint P12 | {mname:9s} | F{sp + 1}/5] Val={bv:.2f}% AUROC={t1:.4f}% AUPRC={t2:.4f}% ({sec:.1f}s)", flush=True)
        res = summarize_folds(m1_l, m2_l)
        res["sec_per_fold"] = round(float(np.mean(t_l)), 1)
        summary["p12_disjoint"][mname] = res
        save_json(out_path, summary)

    print("\n=== PAM-NoOverlap Fold-1 Learning-Rate Probe (mask_seed=42) ===", flush=True)
    tr, va, te, di, ds = load_pam_disjoint(1, data_root=args.data_root, mask_seed=42)
    lr_models = [
        ("SeFT-Full", lambda: SeFTFullModel(di, ds, 8)),
        ("Warpformer-Full", lambda: WarpformerFullModel(di, ds, 8)),
        ("tPatchGNN-Full", lambda: tPatchGNNFullModel(di, ds, 8)),
        ("Ours-9D", lambda: MomentIntervalFormer(di, ds, 8, mom_dim=9, use_gate=True)),
    ]
    for lr_val in [5e-4, 2e-3]:
        lr_key = f"{lr_val:.0e}"
        summary["lr_sensitivity_pam_f1"][lr_key] = {}
        for mname, fn in lr_models:
            seed_everything(43)
            mdl = fn().to(dev)
            bv, t1, t2, sec, _, _ = train_one_fold(mdl, tr, va, te, dev, num_classes=8, epochs=25, bs=64, lr=lr_val)
            summary["lr_sensitivity_pam_f1"][lr_key][mname] = {
                "val_acc": round(bv, 2),
                "test_acc": round(t1, 2),
                "test_f1": round(t2, 2),
                "sec": round(sec, 1),
            }
            save_json(out_path, summary)
            print(f"  [LR={lr_key} | {mname:15s}] Val={bv:.2f}% TestAcc={t1:.2f}% TestF1={t2:.2f}% ({sec:.1f}s)", flush=True)

    for mseed in [43]:
        print(f"\n=== PAM-NoOverlap 5-Fold CV (mask_seed={mseed}) ===", flush=True)
        seed_res, raw_pair = {}, {}
        for mname, fn in [
            ("V0", lambda di, ds: MomentIntervalFormer(di, ds, 8, use_moments=False)),
            ("Ours-9D", lambda di, ds: MomentIntervalFormer(di, ds, 8, mom_dim=9, use_gate=True)),
        ]:
            m1_l, m2_l, t_l = [], [], []
            for sp in range(5):
                tr, va, te, di, ds = load_pam_disjoint(sp + 1, data_root=args.data_root, mask_seed=mseed)
                seed_everything(42 + sp + 1)
                mdl = fn(di, ds).to(dev)
                bv, t1, t2, sec, _, _ = train_one_fold(mdl, tr, va, te, dev, num_classes=8, epochs=25, bs=64, lr=1e-3)
                m1_l.append(t1)
                m2_l.append(t2)
                t_l.append(sec)
                print(f"  [PAM s={mseed} | {mname} | F{sp + 1}/5] Val={bv:.2f}% Acc={t1:.4f}% F1={t2:.4f}% ({sec:.1f}s)", flush=True)
            res = summarize_folds(m1_l, m2_l)
            res["sec_per_fold"] = round(float(np.mean(t_l)), 1)
            seed_res[mname] = res
            raw_pair[mname] = (np.array(m1_l), np.array(m2_l))
        o1, o2 = raw_pair["Ours-9D"]
        b1, b2 = raw_pair["V0"]
        seed_res["paired_t_vs_V0"] = {
            "d_acc": round(float((o1 - b1).mean()), 2),
            "pt_acc": round(float(ttest_rel(o1, b1).pvalue), 4),
            "d_f1": round(float((o2 - b2).mean()), 2),
            "pt_f1": round(float(ttest_rel(o2, b2).pvalue), 4),
        }
        summary["pam_mask_seeds"][str(mseed)] = seed_res
        save_json(out_path, summary)
    print(f"Saved summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
