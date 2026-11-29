# -*- coding: utf-8 -*-
"""Main controlled benchmark and ablation runner for MomentIntervalFormer.

Evaluates capacity-matched full-sequence implementations across P12 (official 5 splits),
P19 (patient-disjoint 5-fold CV), PAM-NoOverlap (window-disjoint 5-fold CV), and
8-fold LOSO PAM, followed by P12 14-D semantic subsets, architectural ablations,
without-replacement sensor dropout, and channel-occlusion attribution.
"""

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
    RaindropFullModel,
    SeFTFullModel,
    WarpformerFullModel,
    tPatchGNNFullModel,
    count_params,
    eval_preds,
    paired_bootstrap_pvalue,
    seed_everything,
    train_one_fold,
)
from moment_interval_former.data import drop_sensors_exact, ensure_p12, load_split


def main():
    parser = argparse.ArgumentParser(description="Run main benchmark suite.")
    parser.add_argument("--data_root", type=str, default="./data")
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev}", flush=True)

    for nm, mdl in [
        ("V0 (Branch A)", MomentIntervalFormer(36, 9, 1, use_moments=False)),
        ("SeFT-Full", SeFTFullModel(36, 9, 1)),
        ("Raindrop-Full", RaindropFullModel(36, 9, 1)),
        ("Warpformer-Full", WarpformerFullModel(36, 9, 1)),
        ("tPatchGNN-Full", tPatchGNNFullModel(36, 9, 1)),
        ("Ours-9D", MomentIntervalFormer(36, 9, 1, mom_dim=9)),
        ("Ours-14D (NoGate)", MomentIntervalFormer(36, 9, 1, mom_dim=14, use_gate=False)),
        ("Ours-14D (Full)", MomentIntervalFormer(36, 9, 1, mom_dim=14, use_gate=True)),
    ]:
        print(f"[PARAMS P12] {nm:22s}: {count_params(mdl):,}", flush=True)

    for ds_name, n_splits, epochs, bs in [
        ("P12", 5, 20, 128),
        ("P19", 5, 20, 256),
        ("PAM-NoOverlap", 5, 25, 64),
        ("PAM-LOSO", 8, 25, 64),
    ]:
        nc = 8 if "PAM" in ds_name else 1
        models_spec = [
            ("SeFT-Full", lambda di, ds, c=nc: SeFTFullModel(di, ds, c)),
            ("Raindrop-Full", lambda di, ds, c=nc: RaindropFullModel(di, ds, c)),
            ("Warpformer-Full", lambda di, ds, c=nc: WarpformerFullModel(di, ds, c)),
            ("tPatchGNN-Full", lambda di, ds, c=nc: tPatchGNNFullModel(di, ds, c)),
            ("V0", lambda di, ds, c=nc: MomentIntervalFormer(di, ds, c, use_moments=False)),
            ("Ours-9D", lambda di, ds, c=nc: MomentIntervalFormer(di, ds, c, mom_dim=9, use_gate=True)),
            ("Ours-14D-NoGate", lambda di, ds, c=nc: MomentIntervalFormer(di, ds, c, mom_dim=14, use_gate=False)),
            ("Ours-14D", lambda di, ds, c=nc: MomentIntervalFormer(di, ds, c, mom_dim=14, use_gate=True)),
        ]
        oof_preds, oof_ys, oof_clusters, fold_scores = {}, None, None, {}
        for mname, fn in models_spec:
            v_l, m1_l, m2_l, t_l, p_all, y_all, c_all = [], [], [], [], [], [], []
            print(f"\n=== [{ds_name}] Running {mname} ({n_splits} Folds) ===", flush=True)
            for sp in range(n_splits):
                sp_arg = sp if ds_name == "PAM-LOSO" else (sp + 1)
                tr, va, te, di, ds = load_split(ds_name, sp_arg, data_root=args.data_root)
                seed_everything(42 + sp + 1)
                mdl = fn(di, ds).to(dev)
                eff_bs = 32 if (mname == "Raindrop-Full" and ds_name in ("P12", "PAM-NoOverlap", "PAM-LOSO")) else bs
                bv, t1, t2, sec, p_te, y_te = train_one_fold(mdl, tr, va, te, dev, nc, epochs=epochs, bs=eff_bs)
                v_l.append(bv)
                m1_l.append(t1)
                m2_l.append(t2)
                t_l.append(sec)
                p_all.append(p_te)
                y_all.append(y_te)
                if ds_name == "PAM-LOSO":
                    c_all.append(np.full(len(y_te), sp, dtype=np.int64))
                print(f"  [Fold {sp + 1}/{n_splits}] Val={bv:.2f}% | Test M1={t1:.4f}%, M2={t2:.4f}% ({sec:.1f}s)", flush=True)
            oof_preds[mname] = np.concatenate(p_all, axis=0)
            oof_ys = np.concatenate(y_all, axis=0)
            if ds_name == "PAM-LOSO":
                oof_clusters = np.concatenate(c_all, axis=0)
            fold_scores[mname] = (np.array(v_l), np.array(m1_l), np.array(m2_l))
            print(
                f"--> [{mname} | {ds_name}] Val={np.mean(v_l):.2f}+/-{np.std(v_l, ddof=1):.2f} | "
                f"M1={np.mean(m1_l):.2f}+/-{np.std(m1_l, ddof=1):.2f} | "
                f"M2={np.mean(m2_l):.2f}+/-{np.std(m2_l, ddof=1):.2f} ({np.mean(t_l):.1f}s) | "
                f"raw1={[round(float(x), 4) for x in m1_l]} raw2={[round(float(x), 4) for x in m2_l]}",
                flush=True,
            )

        refs = ["Ours-9D", "Ours-14D"] + (["Ours-14D-NoGate"] if ds_name in ("P19", "PAM-LOSO") else [])
        for ref in refs:
            print(f"\n--- Paired Comparison vs {ref} on {ds_name} (N_oof={len(oof_ys)}) ---", flush=True)
            _, o1, o2 = fold_scores[ref]
            po = oof_preds[ref]
            for mname, _ in models_spec:
                if mname == ref:
                    continue
                _, b1, b2 = fold_scores[mname]
                pt1 = ttest_rel(o1, b1).pvalue
                pt2 = ttest_rel(o2, b2).pvalue
                pb1, pb2 = paired_bootstrap_pvalue(
                    oof_ys, po, oof_preds[mname], num_classes=nc, n_boot=2000, seed=42, clusters=oof_clusters
                )
                print(
                    f"  vs {mname:16s}: dM1={o1.mean() - b1.mean():+.2f}% (t_p={pt1:.4f}, boot_p={pb1:.4f}) | "
                    f"dM2={o2.mean() - b2.mean():+.2f}% (t_p={pt2:.4f}, boot_p={pb2:.4f})",
                    flush=True,
                )

    print("\n=== P12 14-D Semantic Group & Architectural Ablations ===", flush=True)
    sem_groups = [
        ("DensityOnly (2D: r, log_n)", [0, 1]),
        ("TimingBoundaryOnly (2D: rec, span)", [7, 8]),
        ("PointProcessTimingOnly (5D: rec,span,dt,B)", [7, 8, 9, 10, 11]),
        ("ValueOnly (5D: mu,std,min,max,last)", [2, 3, 4, 5, 6]),
        ("Density+Value (7D)", [0, 1, 2, 3, 4, 5, 6]),
        ("SemGroup-9D (14D-masked)", list(range(9))),
        ("SemGroup-12D (+InterArrival)", list(range(12))),
        ("SemGroup-14D (+Direction)", list(range(14))),
    ]
    for gname, kidx in sem_groups:
        m1_l, m2_l = [], []
        for sp in range(1, 6):
            tr, va, te, di, ds = load_split("P12", sp, data_root=args.data_root)
            seed_everything(42 + sp)
            mdl = MomentIntervalFormer(di, ds, 1, mom_dim=14, keep_indices=kidx, use_gate=True).to(dev)
            _, t1, t2, _, _, _ = train_one_fold(mdl, tr, va, te, dev, 1, epochs=20, bs=128)
            m1_l.append(t1)
            m2_l.append(t2)
        print(
            f"--> [SemGroup {gname:42s}] AUROC={np.mean(m1_l):.2f}+/-{np.std(m1_l, ddof=1):.2f} | "
            f"AUPRC={np.mean(m2_l):.2f}+/-{np.std(m2_l, ddof=1):.2f} | "
            f"raw1={[round(float(x), 4) for x in m1_l]} raw2={[round(float(x), 4) for x in m2_l]}",
            flush=True,
        )

    for aname, fn in [
        ("9D+InputLN", lambda di, ds: MomentIntervalFormer(di, ds, 1, mom_dim=9, use_gate=True, use_val_norm=True)),
        ("14D+InputLN", lambda di, ds: MomentIntervalFormer(di, ds, 1, mom_dim=14, use_gate=True, use_val_norm=True)),
    ]:
        m1_l, m2_l = [], []
        for sp in range(1, 6):
            tr, va, te, di, ds = load_split("P12", sp, data_root=args.data_root)
            seed_everything(42 + sp)
            mdl = fn(di, ds).to(dev)
            _, t1, t2, _, _, _ = train_one_fold(mdl, tr, va, te, dev, 1, epochs=20, bs=128)
            m1_l.append(t1)
            m2_l.append(t2)
        print(
            f"--> [ArchAbl {aname:28s}] AUROC={np.mean(m1_l):.2f}+/-{np.std(m1_l, ddof=1):.2f} | "
            f"AUPRC={np.mean(m2_l):.2f}+/-{np.std(m2_l, ddof=1):.2f} | "
            f"raw1={[round(float(x), 4) for x in m1_l]} raw2={[round(float(x), 4) for x in m2_l]}",
            flush=True,
        )

    print("\n=== P12 Without-Replacement Sensor Dropout & Channel Attribution ===", flush=True)
    drop_specs = [
        ("V0", lambda di, ds: MomentIntervalFormer(di, ds, 1, use_moments=False)),
        ("Moment-MLP-NoGate", lambda di, ds: MomentIntervalFormer(di, ds, 1, mom_dim=14, use_gate=False, use_chan_attn=False)),
        ("Moment-MLP-Gated", lambda di, ds: MomentIntervalFormer(di, ds, 1, mom_dim=14, use_gate=True, use_chan_attn=False)),
        ("Ours-9D", lambda di, ds: MomentIntervalFormer(di, ds, 1, mom_dim=9, use_gate=True, use_chan_attn=True)),
        ("Ours-14D-NoGate", lambda di, ds: MomentIntervalFormer(di, ds, 1, mom_dim=14, use_gate=False, use_chan_attn=True)),
        ("Ours-14D-Full", lambda di, ds: MomentIntervalFormer(di, ds, 1, mom_dim=14, use_gate=True, use_chan_attn=True)),
    ]
    drop_rates = [0.0, 0.1, 0.3, 0.5]
    drop_res = {nm: {dr: ([], []) for dr in drop_rates} for nm, _ in drop_specs}
    attn_folds, perm_folds = [], []
    base_p12 = ensure_p12(args.data_root)
    ts_names = list(np.load(os.path.join(base_p12, "processed_data", "ts_params.npy"), allow_pickle=True))

    for sp in range(1, 6):
        tr, va, te, di, ds = load_split("P12", sp, data_root=args.data_root)
        xte, mte, tte, ste, yte = te
        for nm, fn in drop_specs:
            seed_everything(42 + sp)
            mdl = fn(di, ds).to(dev)
            _, t1, t2, _, _, _ = train_one_fold(mdl, tr, va, te, dev, 1, epochs=20, bs=128)
            for dr in drop_rates:
                if dr == 0.0:
                    a, p = t1, t2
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
                    a, p, _, _ = eval_preds(mdl, d_ld, dev, 1)
                drop_res[nm][dr][0].append(a)
                drop_res[nm][dr][1].append(p)

            if nm == "Ours-9D":
                mdl.eval()
                te_ld = DataLoader(
                    TensorDataset(torch.from_numpy(xte), torch.from_numpy(mte), torch.from_numpy(tte), torch.from_numpy(ste)),
                    batch_size=256,
                    shuffle=False,
                )
                cws = []
                with torch.no_grad():
                    for xb, mb, tb, sb in te_ld:
                        _, cw = mdl(xb.to(dev), mb.to(dev), tb.to(dev), sb.to(dev), return_attn=True)
                        cws.append(cw.squeeze(-1).cpu().numpy())
                attn_folds.append(np.concatenate(cws, axis=0).mean(axis=0) * 100.0)
                ch_imp = np.zeros(di, dtype=np.float64)
                for c_i in range(di):
                    xc, mc = xte.copy(), mte.copy()
                    xc[:, :, c_i] = 0.0
                    mc[:, :, c_i] = 0.0
                    c_ld = DataLoader(
                        TensorDataset(
                            torch.from_numpy(xc),
                            torch.from_numpy(mc),
                            torch.from_numpy(tte),
                            torch.from_numpy(ste),
                            torch.from_numpy(yte),
                        ),
                        batch_size=256,
                        shuffle=False,
                    )
                    _, p_c, _, _ = eval_preds(mdl, c_ld, dev, 1)
                    ch_imp[c_i] = t2 - p_c
                perm_folds.append(ch_imp)

    for nm, _ in drop_specs:
        for dr in drop_rates:
            al, pl = drop_res[nm][dr]
            print(
                f"--> [Drop {int(dr * 100):2d}% | {nm:18s}] AUROC={np.mean(al):.2f}+/-{np.std(al, ddof=1):.2f} | "
                f"AUPRC={np.mean(pl):.2f}+/-{np.std(pl, ddof=1):.2f}",
                flush=True,
            )

    aw = np.stack(attn_folds, axis=0)
    pi = np.stack(perm_folds, axis=0)
    print("\n=== P12 Channel Attribution (Ours-9D) ===", flush=True)
    for rk, ci in enumerate(np.argsort(-aw.mean(axis=0))[:10], 1):
        print(
            f"  Attn Top {rk:2d}: [{ci:2d}] {str(ts_names[ci]):12s} -> "
            f"Attn={aw[:, ci].mean():.2f}%+/-{aw[:, ci].std(ddof=1):.2f}% | dAUPRC={pi[:, ci].mean():+.3f}%",
            flush=True,
        )
    for rk, ci in enumerate(np.argsort(-pi.mean(axis=0))[:10], 1):
        print(
            f"  DropImp Top {rk:2d}: [{ci:2d}] {str(ts_names[ci]):12s} -> "
            f"dAUPRC={pi[:, ci].mean():+.3f}%+/-{pi[:, ci].std(ddof=1):.3f}% | Attn={aw[:, ci].mean():.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
