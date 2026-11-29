# -*- coding: utf-8 -*-
"""Isolated Branch-B step permutation and horizon-normalized time encoding controls."""

import argparse
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from moment_interval_former import (
    MomentIntervalFormer,
    paired_test_summary,
    save_json,
    seed_everything,
    summarize_folds,
    train_eval_fold_per_batch,
)
from moment_interval_former.data import build_p12_disjoint_cache, build_pam_nooverlap, get_fold_tensors


def run_smoke_test(device):
    seed_everything(42)
    b, t_p12, c_p12, ds_p12 = 16, 40, 36, 9
    x = torch.randn(b, t_p12, c_p12, device=device)
    m = (torch.rand(b, t_p12, c_p12, device=device) > 0.7).float()
    t = torch.cumsum(torch.rand(b, t_p12, device=device) * 5.0, dim=1)
    s = torch.randn(b, ds_p12, device=device)
    sv = m.sum(dim=-1) > 0
    sv[~sv.any(dim=-1), 0] = True

    mod_base = MomentIntervalFormer(c_p12, ds_p12, 1, mom_dim=14, branch_b_shuffle_only=False).to(device).eval()
    mod_shuf = MomentIntervalFormer(
        c_p12, ds_p12, 1, mom_dim=14, branch_b_shuffle_only=True, shuf_base_seed=101
    ).to(device).eval()
    mod_shuf.load_state_dict(mod_base.state_dict())

    with torch.no_grad():
        x_b, m_b, sv_b = mod_shuf._permute_for_branch_b(x, m, t, sv)
        d_orig = mod_base.compute_descriptors(x, m, t, sv)
        d_shuf = mod_shuf.compute_descriptors(x_b, m_b, t, sv_b)
        max_inv_err = (d_orig[:, :, :6] - d_shuf[:, :, :6]).abs().max().item()
        max_bnd_diff = (d_orig[:, :, 6:] - d_shuf[:, :, 6:]).abs().max().item()
        out_p12 = mod_shuf(x, m, t, s)

    assert max_inv_err < 1e-4, f"6-D order-free invariance error too large: {max_inv_err}"
    assert max_bnd_diff > 1e-3, f"Expected higher-order descriptors to change: {max_bnd_diff}"
    assert out_p12.shape == (b,)

    t_pam, c_pam = 600, 17
    xp = torch.randn(4, t_pam, c_pam, device=device)
    mp = (torch.rand(4, t_pam, c_pam, device=device) > 0.6).float()
    tp = torch.linspace(0.0, 5.99, t_pam, device=device).unsqueeze(0).expand(4, -1)
    sp = torch.zeros(4, 0, device=device)
    mod_pam = MomentIntervalFormer(c_pam, 0, 8, mom_dim=9, norm_te_scale=100.0).to(device).eval()
    with torch.no_grad():
        out_pam = mod_pam(xp, mp, tp, sp)
    assert out_pam.shape == (4, 8)
    print(f"[Smoke Test] PASS | 6D max_err={max_inv_err:.2e} | 7..14 max_diff={max_bnd_diff:.3f} | P12/PAM OK", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run isolated Branch-B shuffle and NormTE controls.")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--out_dir", type=str, default="./results")
    parser.add_argument("--smoke_test", action="store_true")
    args, _ = parser.parse_known_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device={device} | GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)

    if args.smoke_test:
        run_smoke_test(device)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "branchb_shuffle_and_normte.json")
    t_start = time.perf_counter()

    results = {
        "meta": {
            "script": "scripts/run_branchb_shuffle_and_normte.py",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "seeds": "43..47",
        },
        "p12": {},
        "pam": {},
    }

    print("\n=== Patient-Disjoint P12 (Branch-B Shuffle & NormTE) ===", flush=True)
    p12_data = build_p12_disjoint_cache(args.data_root)
    p12_configs = [
        ("Ours-9D-BranchBShuf", dict(mom_dim=9, branch_b_shuffle_only=True, shuf_base_seed=100, norm_te_scale=None)),
        ("Ours-14D-BranchBShuf", dict(mom_dim=14, branch_b_shuffle_only=True, shuf_base_seed=100, norm_te_scale=None)),
        ("Ours-9D-NormTE", dict(mom_dim=9, branch_b_shuffle_only=False, norm_te_scale=100.0)),
    ]
    for label, kw in p12_configs:
        m1s, m2s, secs = [], [], []
        for sp in range(1, 6):
            tr, va, te, _, _ = get_fold_tensors(p12_data, sp)
            fold_kw = dict(kw)
            if fold_kw.get("branch_b_shuffle_only"):
                fold_kw["shuf_base_seed"] = 100 + sp
            info, _ = train_eval_fold_per_batch(
                lambda k=fold_kw: MomentIntervalFormer(36, 9, 1, **k),
                tr,
                va,
                te,
                num_classes=1,
                batch_size=128,
                epochs=20,
                seed=42 + sp,
                device=device,
            )
            m1s.append(info["m1"])
            m2s.append(info["m2"])
            secs.append(info["elapsed_s"])
            print(f"[P12] {label} F{sp}/5: AUROC={info['m1']:.2f} AUPRC={info['m2']:.2f} ({info['elapsed_s']:.1f}s)", flush=True)
        results["p12"][label] = summarize_folds(m1s, m2s, "AUROC", "AUPRC")
        results["p12"][label]["mean_sec"] = round(float(np.mean(secs)), 2)
        results["meta"]["elapsed_min"] = round((time.perf_counter() - t_start) / 60.0, 2)
        save_json(out_path, results)

    print("\n=== PAM-NoOverlap (mask_seed=42, RawTE vs NormTE) ===", flush=True)
    x_p, m_p, t_p, y_p, _ = build_pam_nooverlap(
        pam_dir=os.path.join(args.data_root, "pamap2"),
        mask_seed=42,
        data_root=args.data_root,
    )
    pam_data = (x_p, m_p, t_p, np.zeros((len(y_p), 0), dtype=np.float32), y_p)
    pam_configs = [
        ("PAM-Ours-9D-RawTE", dict(mom_dim=9, branch_b_shuffle_only=False, norm_te_scale=None)),
        ("PAM-Ours-9D-NormTE", dict(mom_dim=9, branch_b_shuffle_only=False, norm_te_scale=100.0)),
        ("PAM-Ours-14D-NormTE", dict(mom_dim=14, branch_b_shuffle_only=False, norm_te_scale=100.0)),
    ]
    for label, kw in pam_configs:
        m1s, m2s, secs = [], [], []
        for sp in range(1, 6):
            tr, va, te, _, _ = get_fold_tensors(pam_data, sp)
            info, _ = train_eval_fold_per_batch(
                lambda k=kw: MomentIntervalFormer(17, 0, 8, **k),
                tr,
                va,
                te,
                num_classes=8,
                batch_size=64,
                epochs=25,
                seed=42 + sp,
                device=device,
            )
            m1s.append(info["m1"])
            m2s.append(info["m2"])
            secs.append(info["elapsed_s"])
            print(f"[PAM] {label} F{sp}/5: Acc={info['m1']:.2f} F1={info['m2']:.2f} ({info['elapsed_s']:.1f}s)", flush=True)
        results["pam"][label] = summarize_folds(m1s, m2s, "Accuracy", "Macro-F1")
        results["pam"][label]["mean_sec"] = round(float(np.mean(secs)), 2)
        results["meta"]["elapsed_min"] = round((time.perf_counter() - t_start) / 60.0, 2)
        save_json(out_path, results)

    raw9 = results["pam"]["PAM-Ours-9D-RawTE"]
    nrm9 = results["pam"]["PAM-Ours-9D-NormTE"]
    results["pam"]["paired_9D_NormTE_vs_RawTE"] = {
        "acc": paired_test_summary(raw9["raw1"], nrm9["raw1"]),
        "f1": paired_test_summary(raw9["raw2"], nrm9["raw2"]),
    }
    save_json(out_path, results)
    print(f"Saved summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
