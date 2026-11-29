# -*- coding: utf-8 -*-
"""Supplementary record-disjoint P12 and bursty-mask PAM controls (Appendix B, Table B2)."""

import argparse
import math
import os
import sys

import numpy as np
from scipy.stats import t as t_dist
from sklearn.metrics import average_precision_score
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from moment_interval_former import (
    HiPatchLite,
    MomentIntervalFormer,
    RaindropFullModel,
    TimeCHEATLite,
    WarpformerFullModel,
    load_json,
    paired_test_summary,
    save_json,
    seed_everything,
    summarize_folds,
    tPatchGNNFullModel,
    train_eval_fold_per_batch,
)
from moment_interval_former.data import (
    apply_markov_bursty_mask,
    build_p12_disjoint_cache,
    discover_pam_dats,
    disjoint_5fold_indices,
    get_fold_tensors,
    get_p12_channel_names,
    load_pam_bursty,
    permute_dt_schedule,
    standardize_splits,
)


def run_block1_norm_grid(p12_data, epochs=20, device=None):
    configs = [
        ("PreNorm_NoInputLN (Ours-9D)", dict(use_val_norm=False, norm_first=True)),
        ("PreNorm_InputLN (ValNorm)", dict(use_val_norm=True, norm_first=True)),
        ("PostNorm_NoInputLN", dict(use_val_norm=False, norm_first=False)),
        ("PostNorm_InputLN", dict(use_val_norm=True, norm_first=False)),
    ]
    res = {}
    for label, kw in configs:
        m1s, m2s, secs = [], [], []
        for sp in range(1, 6):
            tr, va, te, _, _ = get_fold_tensors(p12_data, sp)
            info, _ = train_eval_fold_per_batch(
                lambda: MomentIntervalFormer(36, 9, 1, mom_dim=9, **kw),
                tr,
                va,
                te,
                num_classes=1,
                batch_size=128,
                epochs=epochs,
                seed=42 + sp,
                device=device,
            )
            m1s.append(info["m1"])
            m2s.append(info["m2"])
            secs.append(info["elapsed_s"])
            print(f"[NormGrid] {label} Fold {sp}/5: AUROC={info['m1']:.2f} AUPRC={info['m2']:.2f} ({info['elapsed_s']:.1f}s)", flush=True)
        res[label] = summarize_folds(m1s, m2s)
        res[label]["mean_sec"] = round(float(np.mean(secs)), 2)
    base = res["PreNorm_NoInputLN (Ours-9D)"]
    res["paired_vs_base"] = {
        k: {"auroc": paired_test_summary(res[k]["raw1"], base["raw1"]), "auprc": paired_test_summary(res[k]["raw2"], base["raw2"])}
        for k in res
        if k != "PreNorm_NoInputLN (Ours-9D)" and isinstance(res[k], dict) and "raw1" in res[k]
    }
    return res


def run_block2_branchb_masking(p12_data, epochs=20, device=None):
    configs = [
        ("Ours-9D-Base", dict(mom_dim=9, mask_unobs_attn=False, shrink_rho=False)),
        ("Ours-9D-MaskAttn", dict(mom_dim=9, mask_unobs_attn=True, shrink_rho=False)),
        ("Ours-14D-Base", dict(mom_dim=14, mask_unobs_attn=False, shrink_rho=False)),
        ("Ours-14D-MaskAttn", dict(mom_dim=14, mask_unobs_attn=True, shrink_rho=False)),
        ("Ours-14D-ShrinkRhoMask", dict(mom_dim=14, mask_unobs_attn=True, shrink_rho=True)),
    ]
    res, trained_9d_models = {}, []
    for label, kw in configs:
        m1s, m2s, umasses = [], [], []
        for sp in range(1, 6):
            tr, va, te, _, _ = get_fold_tensors(p12_data, sp)
            info, mod = train_eval_fold_per_batch(
                lambda: MomentIntervalFormer(36, 9, 1, **kw),
                tr,
                va,
                te,
                num_classes=1,
                batch_size=128,
                epochs=epochs,
                seed=42 + sp,
                device=device,
                measure_unobs_mass=True,
            )
            m1s.append(info["m1"])
            m2s.append(info["m2"])
            umasses.append(info.get("unobs_attn_mass", 0.0))
            if label == "Ours-9D-Base":
                trained_9d_models.append((sp, mod, te))
            print(f"[BranchB] {label} Fold {sp}/5: AUROC={info['m1']:.2f} AUPRC={info['m2']:.2f} unobs_attn={info.get('unobs_attn_mass', 0):.2f}%", flush=True)
        res[label] = summarize_folds(m1s, m2s)
        res[label]["mean_unobs_attn_pct"] = round(float(np.mean(umasses)), 2)
    return res, trained_9d_models


def run_block3_recent_baselines_and_timing(p12_data, epochs=20, device=None, ckpt_cb=None):
    configs = [
        ("TimeCHEAT-Compact (105K)", lambda: TimeCHEATLite(36, 9, 1, d_model=72, n_patches=8), 128, 1, 5),
        ("TimeCHEAT-Wide (210K)", lambda: TimeCHEATLite(36, 9, 1, d_model=104, n_patches=8), 128, 1, 5),
        ("HiPatch-Compact (104K)", lambda: HiPatchLite(36, 9, 1, d_model=72, fine_patches=12), 128, 1, 5),
        ("HiPatch-Wide (206K)", lambda: HiPatchLite(36, 9, 1, d_model=104, fine_patches=12), 128, 1, 5),
        ("Ours-9D (Timing-Fold1)", lambda: MomentIntervalFormer(36, 9, 1, mom_dim=9), 128, 1, 1),
        ("Warpformer-Full (Timing-F1)", lambda: WarpformerFullModel(36, 9, 1, d_w=52, K1=16, K2=8), 128, 1, 1),
        ("tPatchGNN-Full (Timing-F1)", lambda: tPatchGNNFullModel(36, 9, 1, n_patches=10, d_p=72), 128, 1, 1),
        ("Raindrop-EqualStep (bs32x4)", lambda: RaindropFullModel(36, 9, 1, d_ob=64), 32, 4, 1),
    ]
    res = {}
    for label, fn, bs, accum, n_folds in configs:
        m1s, m2s, secs, sp_ep, ms_steps, n_params, opt_steps = [], [], [], [], [], 0, 0
        for sp in range(1, n_folds + 1):
            tr, va, te, _, _ = get_fold_tensors(p12_data, sp)
            info, _ = train_eval_fold_per_batch(
                fn, tr, va, te, num_classes=1, batch_size=bs, epochs=epochs, accum_steps=accum, seed=42 + sp, device=device
            )
            n_params = info["params"]
            opt_steps = info["opt_steps"]
            m1s.append(info["m1"])
            m2s.append(info["m2"])
            secs.append(info["elapsed_s"])
            sp_ep.append(info["sec_per_epoch"])
            ms_steps.append(info["ms_per_step"])
            print(
                f"[RecentBaselines] {label} ({n_params:,}p) Fold {sp}/{n_folds}: AUROC={info['m1']:.2f} AUPRC={info['m2']:.2f} "
                f"({info['elapsed_s']:.1f}s, {info['ms_per_step']:.1f}ms/step)",
                flush=True,
            )
        res[label] = summarize_folds(m1s, m2s)
        res[label]["params"] = int(n_params)
        res[label]["folds_run"] = int(n_folds)
        res[label]["opt_steps"] = int(opt_steps)
        res[label]["mean_sec"] = round(float(np.mean(secs)), 2)
        res[label]["mean_sec_per_epoch"] = round(float(np.mean(sp_ep)), 3)
        res[label]["mean_ms_per_step"] = round(float(np.mean(ms_steps)), 2)
        if ckpt_cb is not None:
            ckpt_cb(res)
    return res


def run_block4_timing_shuffle_and_bursty(p12_data, pam_dir=None, epochs=20, device=None):
    res = {"p12_dt_shuffle": {}}
    for label, mom_dim in [("Ours-9D-dtShuf", 9), ("Ours-14D-dtShuf", 14)]:
        m1s, m2s = [], []
        for sp in range(1, 6):
            tr, va, te, _, _ = get_fold_tensors(p12_data, sp)
            tr_s = (*permute_dt_schedule(tr[0], tr[1], tr[2], seed=100 + sp), tr[3], tr[4])
            va_s = (*permute_dt_schedule(va[0], va[1], va[2], seed=200 + sp), va[3], va[4])
            te_s = (*permute_dt_schedule(te[0], te[1], te[2], seed=300 + sp), te[3], te[4])
            info, _ = train_eval_fold_per_batch(
                lambda: MomentIntervalFormer(36, 9, 1, mom_dim=mom_dim),
                tr_s,
                va_s,
                te_s,
                num_classes=1,
                batch_size=128,
                epochs=epochs,
                seed=42 + sp,
                device=device,
            )
            m1s.append(info["m1"])
            m2s.append(info["m2"])
            print(f"[dtShuffle] {label} Fold {sp}/5: AUROC={info['m1']:.2f} AUPRC={info['m2']:.2f}", flush=True)
        res["p12_dt_shuffle"][label] = summarize_folds(m1s, m2s)

    pam_dats = discover_pam_dats(pam_dir)
    if pam_dats:
        x_p, m_p, t_p, y_p, mean_bc = load_pam_bursty(pam_dats, seed=42)
        s_zero = np.zeros((len(y_p), 0), dtype=np.float32)
        res["pam_bursty"] = {"mean_burstiness_Bc": round(mean_bc, 3)}
        for label, kw in [
            ("V0-BurstyPAM", dict(use_moments=False)),
            ("Ours-9D-BurstyPAM", dict(use_moments=True, mom_dim=9)),
            ("Ours-14D-BurstyPAM", dict(use_moments=True, mom_dim=14)),
        ]:
            m1s, m2s = [], []
            for sp in range(1, 6):
                itr, iva, ite = disjoint_5fold_indices(y_p, sp)
                tr, va, te, _, _ = standardize_splits(
                    x_p[itr], m_p[itr], t_p[itr], s_zero[itr], y_p[itr],
                    x_p[iva], m_p[iva], t_p[iva], s_zero[iva], y_p[iva],
                    x_p[ite], m_p[ite], t_p[ite], s_zero[ite], y_p[ite],
                )
                info, _ = train_eval_fold_per_batch(
                    lambda: MomentIntervalFormer(17, 0, 8, **kw),
                    tr,
                    va,
                    te,
                    num_classes=8,
                    batch_size=64,
                    epochs=max(epochs, 25),
                    seed=42 + sp,
                    device=device,
                )
                m1s.append(info["m1"])
                m2s.append(info["m2"])
            res["pam_bursty"][label] = summarize_folds(m1s, m2s, name_a="Accuracy", name_b="Macro-F1")
    else:
        res["pam_bursty"] = {"status": "skipped (pass --pam_dir ./data/pamap2 to enable)"}
    return res


def run_block5_occlusion_5fold(p12_data, ch_names, pre_trained_models=None, epochs=20, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c_dim = p12_data[0].shape[-1]
    drops_ma = np.zeros((5, c_dim), dtype=np.float64)
    drops_val = np.zeros((5, c_dim), dtype=np.float64)

    for sp in range(1, 6):
        mod, te = None, None
        if pre_trained_models:
            for s_id, m_obj, te_t in pre_trained_models:
                if s_id == sp:
                    mod, te = m_obj, te_t
                    break
        if mod is None:
            tr, va, te, _, _ = get_fold_tensors(p12_data, sp)
            _, mod = train_eval_fold_per_batch(
                lambda: MomentIntervalFormer(36, 9, 1, mom_dim=9),
                tr,
                va,
                te,
                num_classes=1,
                batch_size=128,
                epochs=epochs,
                seed=42 + sp,
                device=device,
            )
        mod.eval()
        xte, mte, tte, ste, yte = te

        def _eval_arr(x_arr, m_arr):
            ds = TensorDataset(torch.from_numpy(x_arr), torch.from_numpy(m_arr), torch.from_numpy(tte), torch.from_numpy(ste))
            dl = DataLoader(ds, batch_size=256, shuffle=False)
            pr = []
            with torch.no_grad():
                for xb, mb, tb, sb in dl:
                    logits = mod(xb.to(device), mb.to(device), tb.to(device), sb.to(device))
                    pr.append(torch.sigmoid(logits.float()).cpu().numpy())
            return average_precision_score(yte, np.concatenate(pr)) * 100.0

        base_auprc = _eval_arr(xte, mte)
        for ch in range(c_dim):
            xm, mm = xte.copy(), mte.copy()
            xm[:, :, ch] = 0.0
            mm[:, :, ch] = 0.0
            drops_ma[sp - 1, ch] = base_auprc - _eval_arr(xm, mm)
            xv = xte.copy()
            xv[:, :, ch] = 0.0
            drops_val[sp - 1, ch] = base_auprc - _eval_arr(xv, mte)
        print(f"[Occlusion] Fold {sp}/5 complete (base AUPRC={base_auprc:.2f}%)", flush=True)

    tcrit = float(t_dist.ppf(0.975, df=4))
    order = np.argsort(-drops_ma.mean(axis=0))[:12]
    top12 = []
    for ch in order:
        name = ch_names[ch] if ch < len(ch_names) else f"Ch_{ch}"
        ma_m, ma_s = float(drops_ma[:, ch].mean()), float(drops_ma[:, ch].std(ddof=1))
        ma_h = tcrit * ma_s / math.sqrt(5.0)
        vo_m, vo_s = float(drops_val[:, ch].mean()), float(drops_val[:, ch].std(ddof=1))
        top12.append(
            {
                "channel": name,
                "missingness_aware_mean": round(ma_m, 3),
                "missingness_aware_std": round(ma_s, 3),
                "missingness_aware_ci": [round(ma_m - ma_h, 3), round(ma_m + ma_h, 3)],
                "value_only_mean": round(vo_m, 3),
                "value_only_std": round(vo_s, 3),
            }
        )
    return {"top12_channels": top12}


def run_smoke_test():
    seed_everything(42)
    dev = torch.device("cpu")
    bsz, t_len, c_dim, d_stat = 8, 48, 36, 9
    x = np.random.randn(bsz, t_len, c_dim).astype(np.float32)
    m = (np.random.rand(bsz, t_len, c_dim) > 0.7).astype(np.float32)
    x = x * m
    t = np.linspace(0.0, 48.0, t_len, dtype=np.float32)[None, :].repeat(bsz, axis=0)
    s = np.random.randn(bsz, d_stat).astype(np.float32)
    y = np.array([0, 1, 0, 1, 0, 0, 1, 1], dtype=np.int64)

    tr = va = te = (x, m, t, s, y)
    for tag, fn in [
        ("PreNorm_NoInputLN", lambda: MomentIntervalFormer(c_dim, d_stat, 1, mom_dim=9, use_val_norm=False, norm_first=True)),
        ("PostNorm_InputLN", lambda: MomentIntervalFormer(c_dim, d_stat, 1, mom_dim=9, use_val_norm=True, norm_first=False)),
        ("Ours-14D-Shrink", lambda: MomentIntervalFormer(c_dim, d_stat, 1, mom_dim=14, mask_unobs_attn=True, shrink_rho=True)),
        ("TimeCHEATLite", lambda: TimeCHEATLite(c_dim, d_stat, 1, d_model=72, n_patches=8)),
        ("HiPatchLite", lambda: HiPatchLite(c_dim, d_stat, 1, d_model=72, fine_patches=12)),
    ]:
        info, _ = train_eval_fold_per_batch(fn, tr, va, te, num_classes=1, batch_size=4, epochs=1, device=dev, measure_unobs_mass=True)
        print(f"[SMOKE] {tag:20s}: params={info['params']:,}, m1={info['m1']:.2f}, sec={info['elapsed_s']:.2f}s", flush=True)

    xs, ms, _ = permute_dt_schedule(x, m, t, seed=99)
    assert xs.shape == x.shape and ms.shape == m.shape
    _, mean_bc = apply_markov_bursty_mask(np.ones((6, 200, 8), dtype=np.float32), np.linspace(0, 10, 200)[None, :].repeat(6, axis=0), seed=42)
    print(f"[SMOKE] dt_shuffle & bursty_mask OK (burstiness B_c={mean_bc:.3f})", flush=True)

    p12_dummy = tuple(np.repeat(arr, 3, axis=0) for arr in (x, m, t, s, y))
    occ = run_block5_occlusion_5fold(p12_dummy, [f"Ch_{i}" for i in range(c_dim)], epochs=1, device=dev)
    print(f"[SMOKE] Occlusion top-1={occ['top12_channels'][0]} | ALL SMOKE TESTS PASSED", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run supplementary normalization, masking, baseline, and occlusion controls.")
    parser.add_argument("--blocks", type=str, default="1,2,3,4,5")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--out_dir", type=str, default="./results")
    parser.add_argument("--pam_dir", type=str, default="./data/pamap2")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    blocks = {int(b.strip()) for b in args.blocks.split(",") if b.strip()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = os.path.join(args.out_dir, "supplementary_controls.json")
    ckpt = load_json(ckpt_path, {"meta": {"script": "scripts/run_supplementary_controls.py"}, "blocks": {}})

    p12_data = build_p12_disjoint_cache(args.data_root)
    ch_names = get_p12_channel_names(args.data_root)
    pre_models = None

    if 1 in blocks:
        ckpt["blocks"]["block1_norm_2x2"] = run_block1_norm_grid(p12_data, epochs=args.epochs, device=device)
        save_json(ckpt_path, ckpt)
    if 2 in blocks:
        b2_res, pre_models = run_block2_branchb_masking(p12_data, epochs=args.epochs, device=device)
        ckpt["blocks"]["block2_branchb_masking"] = b2_res
        save_json(ckpt_path, ckpt)
    if 3 in blocks:
        def _save_b3(partial_res):
            ckpt["blocks"]["block3_2025_baselines"] = partial_res
            save_json(ckpt_path, ckpt)

        ckpt["blocks"]["block3_2025_baselines"] = run_block3_recent_baselines_and_timing(
            p12_data, epochs=args.epochs, device=device, ckpt_cb=_save_b3
        )
        save_json(ckpt_path, ckpt)
    if 4 in blocks:
        ckpt["blocks"]["block4_timing_bursty"] = run_block4_timing_shuffle_and_bursty(
            p12_data, pam_dir=args.pam_dir, epochs=args.epochs, device=device
        )
        save_json(ckpt_path, ckpt)
    if 5 in blocks:
        ckpt["blocks"]["block5_occlusion_5fold"] = run_block5_occlusion_5fold(
            p12_data, ch_names, pre_trained_models=pre_models, epochs=args.epochs, device=device
        )
        save_json(ckpt_path, ckpt)

    print(f"Saved supplementary controls to {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
