#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure-FP32 & Matched-Batch-Size Runtime Benchmark for MomentIntervalFormer (Ours-9D).

Measures Ours-9D under native FP32 precision (without FP16 AMP) under the exact unified
protocol (AdamW lr=1e-3, wd=1e-3, per-epoch CosineAnnealingLR eta_min=1e-5, grad_clip=1.0):
  - Part 1: Full multi-fold evaluation across P12-Disjoint, P19-Disjoint, PAM-NoOverlap,
    and PAM-LOSO at default batch sizes (128, 256, 64, 64).
  - Part 2: Fold-1 timing controls at matched smaller batch sizes forced on memory-heavy
    upstream external baselines on a 16 GB T4 GPU.
"""

import argparse
import glob
import math
import os
import subprocess
import sys
import time

import numpy as np
from scipy.stats import t as t_dist
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from moment_interval_former.data import (  # noqa: E402
    build_p12_disjoint_cache,
    build_p19_cache,
    build_pam_nooverlap,
    disjoint_5fold_indices,
    load_p12_disjoint,
    standardize_splits,
)
from moment_interval_former.model import MomentIntervalFormer  # noqa: E402
from moment_interval_former.training import count_params, save_json, seed_everything  # noqa: E402


DEFAULT_SPECS = {
    "P12-Disjoint": {"n_folds": 5, "bs": 128, "epochs": 20, "num_classes": 1},
    "P19-Disjoint": {"n_folds": 5, "bs": 256, "epochs": 20, "num_classes": 1},
    "PAM-NoOverlap": {"n_folds": 5, "bs": 64, "epochs": 25, "num_classes": 8},
    "PAM-LOSO": {"n_folds": 8, "bs": 64, "epochs": 25, "num_classes": 8},
}

MATCHED_SMALL_BATCHES = {
    "P12-Disjoint": [(64, "mTAND"), (32, "Warpformer"), (16, "Hi-Patch")],
    "P19-Disjoint": [(128, "mTAND"), (64, "Warpformer"), (32, "Hi-Patch")],
    "PAM-NoOverlap": [(32, "Raindrop v2"), (16, "SeFT / Warpformer"), (8, "Hi-Patch")],
    "PAM-LOSO": [(32, "Raindrop v2"), (16, "SeFT / Warpformer"), (8, "Hi-Patch")],
}


def resolve_p19_csv(data_root):
    for cand in (os.path.join(data_root, "p19", "Dataset.csv"), os.path.join(data_root, "Dataset.csv")):
        if os.path.exists(cand):
            return cand
    hits = sorted(glob.glob(os.path.join(data_root, "**", "Dataset.csv"), recursive=True))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"Could not find P19 Dataset.csv under {data_root}")


def load_cohort_fold(ds_name, fold_idx, data_root):
    if ds_name == "P12-Disjoint":
        return load_p12_disjoint(fold_idx, data_root=data_root)
    if ds_name == "P19-Disjoint":
        cache = os.path.join(data_root, "p19_cache.npz")
        csv_path = resolve_p19_csv(data_root) if not os.path.exists(cache) else ""
        x, m, t, s, y = build_p19_cache(csv_path=csv_path, cache=cache)
        itr, iva, ite = disjoint_5fold_indices(y, fold_idx)
        return standardize_splits(
            x[itr], m[itr], t[itr], s[itr], y[itr],
            x[iva], m[iva], t[iva], s[iva], y[iva],
            x[ite], m[ite], t[ite], s[ite], y[ite],
        )
    x, m, t, y, subj = build_pam_nooverlap(
        pam_dir=os.path.join(data_root, "pamap2"),
        cache=os.path.join(data_root, "pam_no_subj.npz"),
        mask_seed=42,
        data_root=data_root,
    )
    s = np.zeros((len(y), 0), dtype=np.float32)
    if ds_name == "PAM-NoOverlap":
        itr, iva, ite = disjoint_5fold_indices(y, fold_idx)
        return standardize_splits(
            x[itr], m[itr], t[itr], s[itr], y[itr],
            x[iva], m[iva], t[iva], s[iva], y[iva],
            x[ite], m[ite], t[ite], s[ite], y[ite],
        )
    m_te = subj == fold_idx
    m_va = subj == ((fold_idx + 1) % 8)
    m_tr = ~(m_te | m_va)
    return standardize_splits(
        x[m_tr], m[m_tr], t[m_tr], s[m_tr], y[m_tr],
        x[m_va], m[m_va], t[m_va], s[m_va], y[m_va],
        x[m_te], m[m_te], t[m_te], s[m_te], y[m_te],
    )


def eval_fp32(model, loader, device, num_classes):
    model.eval()
    preds, ys = [], []
    with torch.no_grad():
        for xb, mb, tb, sb, yb in loader:
            logits = model(xb.to(device), mb.to(device), tb.to(device), sb.to(device)).float()
            probs = torch.sigmoid(logits) if num_classes == 1 else torch.softmax(logits, dim=-1)
            preds.append(probs.cpu().numpy())
            ys.append(yb.numpy())
    p = np.concatenate(preds, axis=0)
    y = np.concatenate(ys, axis=0)
    if num_classes == 1:
        return roc_auc_score(y, p) * 100.0, average_precision_score(y, p) * 100.0
    pred_cls = p.argmax(axis=-1)
    return accuracy_score(y, pred_cls) * 100.0, f1_score(y, pred_cls, average="macro") * 100.0


def run_fp32_fold(tr, va, te, di, ds, device, num_classes, epochs, bs, seed, lr=1e-3):
    seed_everything(seed)
    model = MomentIntervalFormer(
        di, ds, num_classes=num_classes, use_moments=True, mom_dim=9, use_gate=True, use_chan_attn=True
    ).to(device)
    n_params = count_params(model)
    ytr = tr[4]
    tr_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in tr]), batch_size=bs, shuffle=True)
    va_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in va]), batch_size=max(bs * 2, 64), shuffle=False)
    te_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in te]), batch_size=max(bs * 2, 64), shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    if num_classes == 1:
        pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
        crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))
    else:
        crit = nn.CrossEntropyLoss()

    # 2-batch warmup before timed pass so CUDA context initialization does not skew Fold 1
    model.train()
    for step, (xb, mb, tb, sb, yb) in enumerate(tr_ld):
        if step >= 2:
            break
        _ = model(xb.to(device), mb.to(device), tb.to(device), sb.to(device))
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    seed_everything(seed)
    model = MomentIntervalFormer(
        di, ds, num_classes=num_classes, use_moments=True, mom_dim=9, use_gate=True, use_chan_attn=True
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_v, best_st = -1.0, None
    t0 = time.perf_counter()
    train_only_acc = 0.0
    for _ in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        for xb, mb, tb, sb, yb in tr_ld:
            xb, mb, tb, sb = xb.to(device), mb.to(device), tb.to(device), sb.to(device)
            yb = (yb.float() if num_classes == 1 else yb.long()).to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb, mb, tb, sb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_only_acc += time.perf_counter() - ep_t0
        v1, _ = eval_fp32(model, va_ld, device, num_classes)
        if v1 > best_v:
            best_v = v1
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    t1, t2 = eval_fp32(model, te_ld, device, num_classes)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_sec = time.perf_counter() - t0
    return {
        "m1": round(float(t1), 4),
        "m2": round(float(t2), 4),
        "val_best": round(float(best_v), 4),
        "sec": round(float(total_sec), 2),
        "train_epochs_sec": round(float(train_only_acc), 2),
        "params": int(n_params),
        "bs": int(bs),
        "seed": int(seed),
    }


def summarize_cohort(fold_rows):
    a1 = np.array([r["m1"] for r in fold_rows], dtype=np.float64)
    a2 = np.array([r["m2"] for r in fold_rows], dtype=np.float64)
    secs = np.array([r["sec"] for r in fold_rows], dtype=np.float64)
    tr_secs = np.array([r["train_epochs_sec"] for r in fold_rows], dtype=np.float64)
    n = len(fold_rows)
    tc = float(t_dist.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    m1, s1 = float(a1.mean()), float(a1.std(ddof=1)) if n > 1 else 0.0
    m2, s2 = float(a2.mean()), float(a2.std(ddof=1)) if n > 1 else 0.0
    return {
        "n_folds": n,
        "params": fold_rows[0]["params"],
        "bs": fold_rows[0]["bs"],
        "m1": round(m1, 2),
        "s1": round(s1, 2),
        "ci1": [round(m1 - tc * s1 / math.sqrt(n), 2), round(m1 + tc * s1 / math.sqrt(n), 2)],
        "m2": round(m2, 2),
        "s2": round(s2, 2),
        "ci2": [round(m2 - tc * s2 / math.sqrt(n), 2), round(m2 + tc * s2 / math.sqrt(n), 2)],
        "sec_per_fold": round(float(secs.mean()), 1),
        "sec_std": round(float(secs.std(ddof=1)) if n > 1 else 0.0, 2),
        "train_epochs_sec_per_fold": round(float(tr_secs.mean()), 1),
        "folds": fold_rows,
    }


def run_cohort_group(ds_names, data_root, out_dir, gpu_id, worker_tag):
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(gpu_id) if torch.cuda.is_available() else "cpu"
    res = {"gpu": gpu_name, "precision": "FP32 (use_amp=False)", "default_fp32": {}, "matched_bs_fold1": {}}

    for ds in ds_names:
        cfg = DEFAULT_SPECS[ds]
        fold_ids = list(range(cfg["n_folds"])) if ds == "PAM-LOSO" else list(range(1, cfg["n_folds"] + 1))
        rows = []
        print(f"[{worker_tag}] === Part 1: {ds} Ours-9D FP32 (bs={cfg['bs']}, folds={len(fold_ids)}) ===", flush=True)
        for fi in fold_ids:
            tr, va, te, di, dstat = load_cohort_fold(ds, fi, data_root)
            seed = 43 + fi if ds == "PAM-LOSO" else 42 + fi
            r = run_fp32_fold(tr, va, te, di, dstat, device, cfg["num_classes"], cfg["epochs"], cfg["bs"], seed)
            r["fold"] = fi
            rows.append(r)
            print(f"[{worker_tag}]   Fold {fi}: m1={r['m1']:.2f} m2={r['m2']:.2f} sec={r['sec']:.2f}s (train={r['train_epochs_sec']:.2f}s)", flush=True)
        res["default_fp32"][ds] = summarize_cohort(rows)

        print(f"[{worker_tag}] === Part 2: {ds} Fold-1 Matched Small-BS FP32 Controls ===", flush=True)
        f0 = fold_ids[0]
        seed0 = 43 if ds == "PAM-LOSO" else 43
        tr, va, te, di, dstat = load_cohort_fold(ds, f0, data_root)
        small_rows = []
        for s_bs, baseline_ref in MATCHED_SMALL_BATCHES[ds]:
            sr = run_fp32_fold(tr, va, te, di, dstat, device, cfg["num_classes"], cfg["epochs"], s_bs, seed0)
            sr["matched_to"] = baseline_ref
            small_rows.append(sr)
            print(f"[{worker_tag}]   Fold {f0} bs={s_bs} ({baseline_ref}): sec={sr['sec']:.2f}s (train={sr['train_epochs_sec']:.2f}s)", flush=True)
        res["matched_bs_fold1"][ds] = small_rows

    save_json(os.path.join(out_dir, f"fp32_worker_{worker_tag}.json"), res)
    return res


def run_smoke_test():
    dev = torch.device("cpu")
    rng = np.random.RandomState(42)
    x = rng.randn(48, 24, 12).astype(np.float32)
    m = (rng.rand(48, 24, 12) > 0.5).astype(np.float32)
    t = np.tile(np.linspace(0.0, 20.0, 24, dtype=np.float32), (48, 1))
    s = rng.randn(48, 4).astype(np.float32)
    y = rng.randint(0, 2, size=48).astype(np.int64)
    tr = (x[:32], m[:32], t[:32], s[:32], y[:32])
    va = (x[32:40], m[32:40], t[32:40], s[32:40], y[32:40])
    te = (x[40:], m[40:], t[40:], s[40:], y[40:])
    r = run_fp32_fold(tr, va, te, 12, 4, dev, num_classes=1, epochs=2, bs=16, seed=43)
    assert r["params"] > 0 and r["sec"] >= 0.0
    print(f"[SMOKE PASS] Ours-9D FP32 params={r['params']:,} | m1={r['m1']:.2f}% | m2={r['m2']:.2f}% | sec={r['sec']:.2f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=os.environ.get("IMTS_DATA_ROOT", "./data"))
    parser.add_argument("--out_dir", type=str, default=os.environ.get("IMTS_OUT_DIR", "./results"))
    parser.add_argument("--worker", type=str, choices=["all", "0", "1"], default="all")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    os.makedirs(args.out_dir, exist_ok=True)
    if args.worker == "0":
        run_cohort_group(["P12-Disjoint", "PAM-NoOverlap"], args.data_root, args.out_dir, 0, "gpu0")
        return
    if args.worker == "1":
        run_cohort_group(["P19-Disjoint", "PAM-LOSO"], args.data_root, args.out_dir, 1 if torch.cuda.device_count() > 1 else 0, "gpu1")
        return

    # Pre-warm caches before dual-GPU worker spawn to prevent race conditions
    build_p12_disjoint_cache(args.data_root)
    build_p19_cache(csv_path=resolve_p19_csv(args.data_root), cache=os.path.join(args.data_root, "p19_cache.npz"))
    build_pam_nooverlap(
        pam_dir=os.path.join(args.data_root, "pamap2"),
        cache=os.path.join(args.data_root, "pam_no_subj.npz"),
        mask_seed=42,
        data_root=args.data_root,
    )

    t0 = time.perf_counter()
    if torch.cuda.device_count() >= 2:
        p0 = subprocess.Popen([sys.executable, __file__, "--worker", "0", "--data_root", args.data_root, "--out_dir", args.out_dir])
        p1 = subprocess.Popen([sys.executable, __file__, "--worker", "1", "--data_root", args.data_root, "--out_dir", args.out_dir])
        rc0, rc1 = p0.wait(), p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"Worker failed: rc0={rc0}, rc1={rc1}")
        import json
        with open(os.path.join(args.out_dir, "fp32_worker_gpu0.json"), encoding="utf-8") as f:
            r0 = json.load(f)
        with open(os.path.join(args.out_dir, "fp32_worker_gpu1.json"), encoding="utf-8") as f:
            r1 = json.load(f)
        merged = {
            "meta": {
                "precision": "FP32 (use_amp=False)",
                "optimizer": "AdamW(lr=1e-3, wd=1e-3) + per-epoch CosineAnnealingLR(eta_min=1e-5) + grad_clip=1.0",
                "gpu_count": torch.cuda.device_count(),
                "gpu_name": r0["gpu"],
                "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
            },
            "default_fp32": {**r0["default_fp32"], **r1["default_fp32"]},
            "matched_bs_fold1": {**r0["matched_bs_fold1"], **r1["matched_bs_fold1"]},
        }
    else:
        r = run_cohort_group(["P12-Disjoint", "P19-Disjoint", "PAM-NoOverlap", "PAM-LOSO"], args.data_root, args.out_dir, 0, "single")
        merged = {
            "meta": {
                "precision": "FP32 (use_amp=False)",
                "optimizer": "AdamW(lr=1e-3, wd=1e-3) + per-epoch CosineAnnealingLR(eta_min=1e-5) + grad_clip=1.0",
                "gpu_count": torch.cuda.device_count(),
                "gpu_name": r["gpu"],
                "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
            },
            "default_fp32": r["default_fp32"],
            "matched_bs_fold1": r["matched_bs_fold1"],
        }

    out_path = os.path.join(args.out_dir, "fp32_runtime_benchmark.json")
    save_json(out_path, merged)
    print(f"Saved pure-FP32 runtime benchmark -> {out_path} ({merged['meta']['elapsed_min']} min)")


if __name__ == "__main__":
    main()
