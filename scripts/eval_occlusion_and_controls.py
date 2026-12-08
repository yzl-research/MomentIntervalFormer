# -*- coding: utf-8 -*-
"""Record-disjoint 5-fold P12 channel occlusion attribution using train_one_fold."""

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
    MomentIntervalFormer,
    load_json,
    save_json,
    seed_everything,
    train_one_fold,
)
from moment_interval_former.data import (
    build_p12_disjoint_cache,
    get_fold_tensors,
    get_p12_channel_names,
)


def run_block5_occlusion_5fold(p12_data, ch_names, epochs=20, device=None):
    """Evaluate missingness-aware vs. value-only channel occlusion across P12-Disjoint."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c_dim = p12_data[0].shape[-1]
    drops_ma = np.zeros((5, c_dim), dtype=np.float64)
    drops_val = np.zeros((5, c_dim), dtype=np.float64)
    attn_folds = np.zeros((5, c_dim), dtype=np.float64)
    base_auprcs = np.zeros(5, dtype=np.float64)

    for sp in range(1, 6):
        tr, va, te, _, _ = get_fold_tensors(p12_data, sp)
        seed_everything(42 + sp)
        mod = MomentIntervalFormer(c_dim, 9, 1, mom_dim=9).to(device)
        train_one_fold(mod, tr, va, te, device, num_classes=1, epochs=epochs, bs=128, lr=1e-3)
        mod.eval()
        xte, mte, tte, ste, yte = te

        def _eval_arr(x_arr, m_arr, collect_attn=False):
            ds = TensorDataset(torch.from_numpy(x_arr), torch.from_numpy(m_arr), torch.from_numpy(tte), torch.from_numpy(ste))
            dl = DataLoader(ds, batch_size=256, shuffle=False)
            pr, atts = [], []
            with torch.no_grad():
                for xb, mb, tb, sb in dl:
                    if collect_attn:
                        logits, cw = mod(xb.to(device), mb.to(device), tb.to(device), sb.to(device), return_attn=True)
                        if cw is not None:
                            atts.append(cw.squeeze(-1).float().cpu().numpy())
                    else:
                        logits = mod(xb.to(device), mb.to(device), tb.to(device), sb.to(device))
                    pr.append(torch.sigmoid(logits.float()).cpu().numpy())
            auprc = average_precision_score(yte, np.concatenate(pr)) * 100.0
            if collect_attn and atts:
                return auprc, np.concatenate(atts, axis=0).mean(axis=0) * 100.0
            return auprc

        base_auprc, mean_attn_pct = _eval_arr(xte, mte, collect_attn=True)
        base_auprcs[sp - 1] = base_auprc
        attn_folds[sp - 1] = mean_attn_pct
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
                "mean_attn_weight_pct": round(float(attn_folds[:, ch].mean()), 3),
            }
        )
    attn_weights_pct = {
        (ch_names[ch] if ch < len(ch_names) else f"Ch_{ch}"): round(float(attn_folds[:, ch].mean()), 3)
        for ch in range(c_dim)
    }
    return {
        "schedule": "epoch",
        "base_auprc_mean": round(float(base_auprcs.mean()), 2),
        "base_auprc_std": round(float(base_auprcs.std(ddof=1)), 2),
        "top12_channels": top12,
        "mean_attn_weights_pct": attn_weights_pct,
    }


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

    p12_dummy = tuple(np.repeat(arr, 3, axis=0) for arr in (x, m, t, s, y))
    occ_ep = run_block5_occlusion_5fold(p12_dummy, [f"Ch_{i}" for i in range(c_dim)], epochs=1, device=dev)
    assert len(occ_ep["mean_attn_weights_pct"]) == c_dim
    assert len(occ_ep["top12_channels"]) == 12
    print(f"[SMOKE] Occlusion epoch OK; top-1={occ_ep['top12_channels'][0]} | ALL SMOKE TESTS PASSED", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run 5-fold record-disjoint P12 occlusion attribution.")
    parser.add_argument("--blocks", type=str, default="5")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--out_dir", type=str, default="./results")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    blocks = {int(b.strip()) for b in args.blocks.split(",") if b.strip()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = os.path.join(args.out_dir, "supplementary_controls.json")
    ckpt = load_json(ckpt_path, {"meta": {"script": "scripts/eval_occlusion_and_controls.py", "schedule": "epoch"}, "blocks": {}})
    ckpt["meta"] = {"script": "scripts/eval_occlusion_and_controls.py", "schedule": "epoch"}

    if 5 in blocks:
        p12_data = build_p12_disjoint_cache(args.data_root)
        ch_names = get_p12_channel_names(args.data_root)
        ckpt["blocks"]["block5_occlusion_5fold"] = run_block5_occlusion_5fold(
            p12_data, ch_names, epochs=args.epochs, device=device
        )
        save_json(ckpt_path, ckpt)

    print(f"Saved occlusion attribution results to {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
