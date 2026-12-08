#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified Calibration & Table B2 Verification Runner for MomentIntervalFormer.

Executes across dual GPUs (worker0 / worker1) under a single unified optimization
protocol (AdamW lr=1e-3, wd=1e-3, per-epoch CosineAnnealingLR eta_min=1e-5,
gradient-norm clip 1.0, FP16 AMP with FP32 Branch B descriptors):
  - Part A: V0, Ours-9D, Ours-14D, and Ours-14D-NoGate across P12-Disjoint,
    P19-Disjoint, PAM-NoOverlap, and PAM-LOSO, logging ranking/classification
    metrics plus raw Brier score, temperature-scaled Brier/ECE, and (for binary
    clinical tasks) Platt-calibrated Brier/ECE, alongside full P12-Disjoint
    results for Ours-14D-NoGate.
  - Part B: Unified Table B2 sensitivity controls (2x2 Norm grid, MaskAttn,
    Mask+Shrink, NormTE, Joint dtShuf, Isolated BranchBShuf) under the exact same
    per-epoch clipped optimizer as Tables 1--4.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import t as t_dist
from scipy.stats import ttest_rel
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from moment_interval_former import MomentIntervalFormer, seed_everything
from moment_interval_former.data import (
    build_p12_disjoint_cache,
    build_p19_cache,
    build_pam_nooverlap,
    disjoint_5fold_indices,
    permute_dt_schedule,
    standardize_splits,
)


# ---------------------------------------------------------------------------
# Environment / CLI Defaults
# ---------------------------------------------------------------------------


def default_out_dir():
    return os.environ.get("IMTS_OUT_DIR", "./results")


def default_data_root():
    return os.environ.get("IMTS_DATA_ROOT", "./data")


# ---------------------------------------------------------------------------
# Dataset Fold Dispatcher (imports shared zero-leakage loaders from package)
# ---------------------------------------------------------------------------


def get_fold_tensors(cache_data, ds_name, split_idx):
    if ds_name in ("P12-Disjoint", "P19-Disjoint"):
        x, m, t, s, y = cache_data
        itr, iva, ite = disjoint_5fold_indices(y, split_idx)
        return standardize_splits(
            x[itr], m[itr], t[itr], s[itr], y[itr],
            x[iva], m[iva], t[iva], s[iva], y[iva],
            x[ite], m[ite], t[ite], s[ite], y[ite],
        )
    if ds_name == "PAM-NoOverlap":
        x, m, t, y, _ = cache_data
        s = np.zeros((len(y), 0), dtype=np.float32)
        itr, iva, ite = disjoint_5fold_indices(y, split_idx)
        return standardize_splits(
            x[itr], m[itr], t[itr], s[itr], y[itr],
            x[iva], m[iva], t[iva], s[iva], y[iva],
            x[ite], m[ite], t[ite], s[ite], y[ite],
        )
    if ds_name == "PAM-LOSO":
        x, m, t, y, subj = cache_data
        s = np.zeros((len(y), 0), dtype=np.float32)
        m_te = subj == split_idx
        m_va = subj == ((split_idx + 1) % 8)
        m_tr = ~(m_te | m_va)
        return standardize_splits(
            x[m_tr], m[m_tr], t[m_tr], s[m_tr], y[m_tr],
            x[m_va], m[m_va], t[m_va], s[m_va], y[m_va],
            x[m_te], m[m_te], t[m_te], s[m_te], y[m_te],
        )
    raise ValueError(f"Unknown dataset: {ds_name}")


# ---------------------------------------------------------------------------
# Calibration & Summary Metrics
# ---------------------------------------------------------------------------


def compute_ece(probs, y_true, num_classes=1, n_bins=15):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    if num_classes == 1:
        conf = np.clip(probs.astype(np.float64), 0.0, 1.0)
        targets = y_true.astype(np.float64)
        ece = 0.0
        n = max(len(conf), 1)
        for lo, hi in zip(bins[:-1], bins[1:]):
            if lo == 0.0:
                mask = (conf >= lo) & (conf <= hi)
            else:
                mask = (conf > lo) & (conf <= hi)
            if np.any(mask):
                ece += (float(mask.sum()) / n) * abs(float(targets[mask].mean()) - float(conf[mask].mean()))
        return float(ece)
    conf = np.clip(probs.max(axis=-1).astype(np.float64), 0.0, 1.0)
    corr = (probs.argmax(axis=-1) == y_true).astype(np.float64)
    ece = 0.0
    n = max(len(conf), 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if lo == 0.0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        if np.any(mask):
            ece += (float(mask.sum()) / n) * abs(float(corr[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def _sigmoid_np(z):
    zc = np.clip(z.astype(np.float64), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _softmax_np(z):
    zm = z.astype(np.float64) - z.astype(np.float64).max(axis=-1, keepdims=True)
    ez = np.exp(zm)
    return ez / ez.sum(axis=-1, keepdims=True)


def _binary_nll(logits, y_true):
    z = logits.astype(np.float64)
    y = y_true.astype(np.float64)
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def _multiclass_nll(logits, y_true):
    zf = logits.astype(np.float64)
    z_shift = zf - zf.max(axis=-1, keepdims=True)
    logsumexp = np.log(np.exp(z_shift).sum(axis=-1))
    target_logits = z_shift[np.arange(len(y_true)), y_true.astype(np.int64)]
    return float(np.mean(logsumexp - target_logits))


def evaluate_with_calibration(z_va, y_va, z_te, y_te, num_classes=1, pos_w=1.0):
    if num_classes == 1:
        p_raw = _sigmoid_np(z_te)
        m1 = roc_auc_score(y_te, p_raw) * 100.0
        m2 = average_precision_score(y_te, p_raw) * 100.0
        brier_raw = brier_score_loss(y_te, np.clip(p_raw, 0.0, 1.0))
        ece_raw = compute_ece(p_raw, y_te, num_classes=1)

        res_temp = minimize_scalar(
            lambda T: _binary_nll(z_va / max(T, 1e-3), y_va),
            bounds=(0.05, 20.0),
            method="bounded",
        )
        t_opt = float(res_temp.x)
        p_temp = _sigmoid_np(z_te / t_opt)
        brier_temp = brier_score_loss(y_te, np.clip(p_temp, 0.0, 1.0))
        ece_temp = compute_ece(p_temp, y_te, num_classes=1)

        b_init = -math.log(max(float(pos_w), 1.0))
        res_platt = minimize(
            lambda ab: _binary_nll(ab[0] * z_va + ab[1], y_va),
            x0=np.array([1.0, b_init], dtype=np.float64),
            bounds=[(0.05, 20.0), (-20.0, 20.0)],
            method="L-BFGS-B",
        )
        a_opt, b_opt = float(res_platt.x[0]), float(res_platt.x[1])
        p_platt = _sigmoid_np(a_opt * z_te + b_opt)
        brier_platt = brier_score_loss(y_te, np.clip(p_platt, 0.0, 1.0))
        ece_platt = compute_ece(p_platt, y_te, num_classes=1)
        return {
            "m1": float(m1),
            "m2": float(m2),
            "brier_raw": float(brier_raw),
            "brier_temp": float(brier_temp),
            "brier_platt": float(brier_platt),
            "ece_raw": float(ece_raw),
            "ece_temp": float(ece_temp),
            "ece_platt": float(ece_platt),
            "temp_T": t_opt,
            "platt_a": a_opt,
            "platt_b": b_opt,
        }

    p_raw = _softmax_np(z_te)
    pred_cls = p_raw.argmax(axis=-1)
    m1 = accuracy_score(y_te, pred_cls) * 100.0
    m2 = f1_score(y_te, pred_cls, average="macro") * 100.0
    onehot = np.eye(num_classes, dtype=np.float64)[y_te.astype(np.int64)]
    brier_raw = float(np.mean(np.sum((p_raw - onehot) ** 2, axis=-1)))
    ece_raw = compute_ece(p_raw, y_te, num_classes=num_classes)

    res_temp = minimize_scalar(
        lambda T: _multiclass_nll(z_va / max(T, 1e-3), y_va),
        bounds=(0.05, 20.0),
        method="bounded",
    )
    t_opt = float(res_temp.x)
    p_temp = _softmax_np(z_te / t_opt)
    brier_temp = float(np.mean(np.sum((p_temp - onehot) ** 2, axis=-1)))
    ece_temp = compute_ece(p_temp, y_te, num_classes=num_classes)
    return {
        "m1": float(m1),
        "m2": float(m2),
        "brier_raw": float(brier_raw),
        "brier_temp": float(brier_temp),
        "ece_raw": float(ece_raw),
        "ece_temp": float(ece_temp),
        "temp_T": t_opt,
    }


def predict_logits(model, loader, device, collect_unobs=False):
    model.eval()
    zs, ys, umass = [], [], []
    use_amp = device.type == "cuda"
    amp_dev = "cuda" if use_amp else "cpu"
    with torch.no_grad():
        for xb, mb, tb, sb, yb in loader:
            xb, mb, tb, sb = xb.to(device), mb.to(device), tb.to(device), sb.to(device)
            with torch.amp.autocast(amp_dev, dtype=torch.float16, enabled=use_amp):
                if collect_unobs and getattr(model, "use_moments", False):
                    logits, um = model(xb, mb, tb, sb, return_unobs_mass=True)
                    if um is not None:
                        umass.append(um.cpu().numpy())
                else:
                    logits = model(xb, mb, tb, sb)
            zs.append(logits.float().cpu().numpy())
            ys.append(yb.numpy())
    z_all = np.concatenate(zs, axis=0)
    y_all = np.concatenate(ys, axis=0)
    mean_um = float(np.concatenate(umass).mean() * 100.0) if umass else None
    return z_all, y_all, mean_um


def train_eval_unified_fold(
    model_fn,
    tr,
    va,
    te,
    device,
    num_classes=1,
    epochs=20,
    bs=128,
    lr=1e-3,
    seed=43,
    measure_unobs_mass=False,
):
    """Exact unified training protocol (per-epoch CosineAnnealingLR + grad clip 1.0)."""
    seed_everything(seed)
    model = model_fn().to(device)
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    ytr = tr[4]
    tr_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in tr]), batch_size=bs, shuffle=True)
    va_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in va]), batch_size=max(bs * 2, 128), shuffle=False)
    te_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in te]), batch_size=max(bs * 2, 128), shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    if num_classes == 1:
        pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
        crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))
    else:
        pos_w = 1.0
        crit = nn.CrossEntropyLoss()

    use_amp = device.type == "cuda"
    amp_dev = "cuda" if use_amp else "cpu"
    scaler = torch.amp.GradScaler(amp_dev, enabled=use_amp)

    best_v, best_st = -1.0, None
    t0 = time.time()
    for _ in range(1, epochs + 1):
        model.train()
        for xb, mb, tb, sb, yb in tr_ld:
            xb, mb, tb, sb = xb.to(device), mb.to(device), tb.to(device), sb.to(device)
            yb = (yb.float() if num_classes == 1 else yb.long()).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(amp_dev, dtype=torch.float16, enabled=use_amp):
                loss = crit(model(xb, mb, tb, sb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()
        z_va_ep, y_va_ep, _ = predict_logits(model, va_ld, device, collect_unobs=False)
        if num_classes == 1:
            v1 = roc_auc_score(y_va_ep, _sigmoid_np(z_va_ep)) * 100.0
        else:
            v1 = accuracy_score(y_va_ep, z_va_ep.argmax(axis=-1)) * 100.0
        if v1 > best_v:
            best_v = v1
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    sec = time.time() - t0
    model.load_state_dict(best_st)
    z_va, y_va, _ = predict_logits(model, va_ld, device, collect_unobs=False)
    z_te, y_te, mean_um = predict_logits(model, te_ld, device, collect_unobs=measure_unobs_mass)
    metrics = evaluate_with_calibration(z_va, y_va, z_te, y_te, num_classes=num_classes, pos_w=pos_w)
    metrics["val_best"] = round(float(best_v), 4)
    metrics["sec"] = float(sec)
    metrics["params"] = n_params
    if mean_um is not None:
        metrics["unobs_attn_pct"] = float(mean_um)
    return metrics


def summarize_records(fold_records):
    n = len(fold_records)
    tcrit = float(t_dist.ppf(0.975, df=n - 1))
    out = {"n_folds": n, "params": fold_records[0]["params"], "folds": fold_records}
    keys = ["m1", "m2", "brier_raw", "brier_temp", "ece_raw", "ece_temp", "sec"]
    if "brier_platt" in fold_records[0]:
        keys.extend(["brier_platt", "ece_platt"])
    if "unobs_attn_pct" in fold_records[0]:
        keys.append("unobs_attn_pct")
    for k in keys:
        vals = np.array([r[k] for r in fold_records], dtype=np.float64)
        mu = float(vals.mean())
        sd = float(vals.std(ddof=1)) if n > 1 else 0.0
        hw = tcrit * sd / math.sqrt(max(n, 1))
        dec = 4 if ("brier" in k or "ece" in k) else (1 if k == "sec" else 2)
        out[k] = round(mu, dec)
        out[f"{k}_std"] = round(sd, dec)
        if k in ("m1", "m2"):
            out[f"raw_{k}"] = [round(float(v), 4) for v in vals]
            out[f"ci_{k}"] = [round(mu - hw, 2), round(mu + hw, 2)]
        else:
            out[f"raw_{k}"] = [round(float(v), 5 if ("brier" in k or "ece" in k) else 2) for v in vals]
    return out


# ---------------------------------------------------------------------------
# Worker & Orchestrator Entrypoints
# ---------------------------------------------------------------------------


def run_job(ds_name, ds_cache, label, model_kwargs, device, dt_shuffle=False, measure_unobs=False):
    cfg = {
        "P12-Disjoint": dict(nc=1, bs=128, epochs=20, folds=list(range(1, 6)), seed_base=42),
        "P19-Disjoint": dict(nc=1, bs=256, epochs=20, folds=list(range(1, 6)), seed_base=42),
        "PAM-NoOverlap": dict(nc=8, bs=64, epochs=25, folds=list(range(1, 6)), seed_base=42),
        "PAM-LOSO": dict(nc=8, bs=64, epochs=25, folds=list(range(0, 8)), seed_base=43),
    }[ds_name]

    recs = []
    for sp in cfg["folds"]:
        tr, va, te, di, d_stat = get_fold_tensors(ds_cache, ds_name, sp)
        if dt_shuffle:
            tr = (*permute_dt_schedule(tr[0], tr[1], tr[2], seed=100 + sp), tr[3], tr[4])
            va = (*permute_dt_schedule(va[0], va[1], va[2], seed=200 + sp), va[3], va[4])
            te = (*permute_dt_schedule(te[0], te[1], te[2], seed=300 + sp), te[3], te[4])
        seed = cfg["seed_base"] + sp
        m = train_eval_unified_fold(
            lambda: MomentIntervalFormer(di, d_stat, cfg["nc"], **model_kwargs),
            tr, va, te,
            device=device,
            num_classes=cfg["nc"],
            epochs=cfg["epochs"],
            bs=cfg["bs"],
            lr=1e-3,
            seed=seed,
            measure_unobs_mass=measure_unobs,
        )
        m["fold"] = sp
        m["seed"] = seed
        recs.append(m)
        extra = f" | Br={m['brier_raw']:.4f}" + (f"/Platt={m['brier_platt']:.4f}" if "brier_platt" in m else f"/Temp={m['brier_temp']:.4f}")
        print(f"  [{ds_name} | {label:22s} | F{sp}] M1={m['m1']:.2f}% M2={m['m2']:.2f}%{extra} ({m['sec']:.1f}s)", flush=True)
    return summarize_records(recs)


def save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def run_worker(worker_id, data_root, out_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    worker_path = os.path.join(out_dir, f"worker{worker_id}.json")
    out = {"worker": worker_id, "device": str(device), "part_a": {}, "part_b": {}}

    base_variants = [
        ("V0", dict(use_moments=False)),
        ("Ours-9D", dict(mom_dim=9, use_gate=True)),
        ("Ours-14D", dict(mom_dim=14, use_gate=True)),
        ("Ours-14D-NoGate", dict(mom_dim=14, use_gate=False)),
    ]

    if worker_id == 0:
        p12_c = build_p12_disjoint_cache(data_root)
        pam_c = build_pam_nooverlap(data_root, mask_seed=42)

        out["part_a"]["P12-Disjoint"] = {}
        for nm, kw in base_variants:
            out["part_a"]["P12-Disjoint"][nm] = run_job(
                "P12-Disjoint", p12_c, nm, kw, device, measure_unobs=(nm in ("Ours-9D", "Ours-14D"))
            )
            save_json(worker_path, out)

        out["part_a"]["PAM-NoOverlap"] = {}
        for nm, kw in base_variants:
            out["part_a"]["PAM-NoOverlap"][nm] = run_job("PAM-NoOverlap", pam_c, nm, kw, device)
            save_json(worker_path, out)

        out["part_b"]["P12-Disjoint"] = {}
        b_g1 = [
            ("PreNorm-InputLN", dict(mom_dim=9, use_val_norm=True, norm_first=True), False, False),
            ("PostNorm-NoInputLN", dict(mom_dim=9, use_val_norm=False, norm_first=False), False, False),
            ("PostNorm-InputLN", dict(mom_dim=9, use_val_norm=True, norm_first=False), False, False),
            ("Ours-9D-MaskAttn", dict(mom_dim=9, mask_unobs_attn=True), False, True),
            ("Ours-9D-NormTE", dict(mom_dim=9, norm_te_scale=100.0), False, False),
            ("Ours-14D-MaskAttn", dict(mom_dim=14, mask_unobs_attn=True), False, True),
        ]
        for nm, kw, dts, mu in b_g1:
            out["part_b"]["P12-Disjoint"][nm] = run_job("P12-Disjoint", p12_c, nm, kw, device, dt_shuffle=dts, measure_unobs=mu)
            save_json(worker_path, out)

        out["part_b"]["PAM-NoOverlap"] = {
            "Ours-9D-NormTE": run_job("PAM-NoOverlap", pam_c, "Ours-9D-NormTE", dict(mom_dim=9, norm_te_scale=100.0), device)
        }
        save_json(worker_path, out)

    elif worker_id == 1:
        p19_c = build_p19_cache(data_root)
        pam_c = build_pam_nooverlap(data_root, mask_seed=42)
        p12_c = build_p12_disjoint_cache(data_root)

        out["part_a"]["P19-Disjoint"] = {}
        for nm, kw in base_variants:
            out["part_a"]["P19-Disjoint"][nm] = run_job("P19-Disjoint", p19_c, nm, kw, device)
            save_json(worker_path, out)

        out["part_a"]["PAM-LOSO"] = {}
        for nm, kw in base_variants:
            out["part_a"]["PAM-LOSO"][nm] = run_job("PAM-LOSO", pam_c, nm, kw, device)
            save_json(worker_path, out)

        out["part_b"]["P12-Disjoint"] = {}
        b_g2 = [
            ("Ours-9D-dtShuf", dict(mom_dim=9), True, False),
            ("Ours-9D-BranchBShuf", dict(mom_dim=9, branch_b_shuffle_only=True, shuf_base_seed=100), False, False),
            ("Ours-14D-MaskShrink", dict(mom_dim=14, mask_unobs_attn=True, shrink_rho=True), False, True),
            ("Ours-14D-dtShuf", dict(mom_dim=14), True, False),
            ("Ours-14D-BranchBShuf", dict(mom_dim=14, branch_b_shuffle_only=True, shuf_base_seed=100), False, False),
        ]
        for nm, kw, dts, mu in b_g2:
            out["part_b"]["P12-Disjoint"][nm] = run_job("P12-Disjoint", p12_c, nm, kw, device, dt_shuffle=dts, measure_unobs=mu)
            save_json(worker_path, out)


def run_smoke_test():
    device = torch.device("cpu")
    seed_everything(42)
    b, t_len, c_dim, d_stat = 32, 32, 36, 9
    x = np.random.randn(b, t_len, c_dim).astype(np.float32)
    m = (np.random.rand(b, t_len, c_dim) > 0.7).astype(np.float32)
    x = x * m
    t = np.linspace(0.0, 48.0, t_len, dtype=np.float32)[None, :].repeat(b, axis=0)
    s = np.random.randn(b, d_stat).astype(np.float32)
    y = np.array(([0] * 26) + ([1] * 6), dtype=np.int64)
    tr = va = te = (x, m, t, s, y)

    m_bin = train_eval_unified_fold(
        lambda: MomentIntervalFormer(c_dim, d_stat, 1, mom_dim=9),
        tr, va, te, device=device, num_classes=1, epochs=1, bs=16, seed=43, measure_unobs_mass=True,
    )
    assert "brier_raw" in m_bin and "brier_platt" in m_bin and "ece_platt" in m_bin

    y_mc = np.arange(b, dtype=np.int64) % 8
    tr_m = va_m = te_m = (x[:, :, :17], m[:, :, :17], t, np.zeros((b, 0), dtype=np.float32), y_mc)
    m_mc = train_eval_unified_fold(
        lambda: MomentIntervalFormer(17, 0, 8, use_moments=False),
        tr_m, va_m, te_m, device=device, num_classes=8, epochs=1, bs=16, seed=43,
    )
    assert m_mc["params"] == 73992, f"Expected PAM V0 params=73992, got {m_mc['params']}"
    assert "brier_raw" in m_mc and "brier_temp" in m_mc
    print(
        f"[SMOKE PASS] Bin brier={m_bin['brier_raw']:.4f}->Platt={m_bin['brier_platt']:.4f} | "
        f"PAM V0 params={m_mc['params']} brier={m_mc['brier_raw']:.4f}->Temp={m_mc['brier_temp']:.4f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Unified Calibration & Table B2 Controls")
    parser.add_argument("--out_dir", type=str, default=default_out_dir())
    parser.add_argument("--data_root", type=str, default=default_data_root())
    parser.add_argument("--worker", type=int, default=None, choices=[0, 1])
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    if args.worker is not None:
        run_worker(args.worker, args.data_root, args.out_dir)
        return

    # Parent orchestrator: build all caches sequentially to prevent race conditions
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.data_root, exist_ok=True)
    print(f"[*] Building caches under {args.data_root} ...", flush=True)
    x12, _, _, _, y12 = build_p12_disjoint_cache(args.data_root)
    x19, _, _, _, y19 = build_p19_cache(args.data_root)
    xp, _, _, yp, sp = build_pam_nooverlap(args.data_root, mask_seed=42)
    print(f"[*] Caches ready | P12={x12.shape} pos={int(y12.sum())} | P19={x19.shape} pos={int(y19.sum())} | PAM={xp.shape}", flush=True)

    n_gpus = torch.cuda.device_count()
    procs = []
    for wid in (0, 1):
        env = os.environ.copy()
        if n_gpus >= 2:
            env["CUDA_VISIBLE_DEVICES"] = str(wid)
        elif n_gpus == 1:
            env["CUDA_VISIBLE_DEVICES"] = "0"
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", str(wid), "--out_dir", args.out_dir, "--data_root", args.data_root]
        procs.append(subprocess.Popen(cmd, env=env))
    for p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Worker exited with code {rc}")

    w0 = json.load(open(os.path.join(args.out_dir, "worker0.json"), encoding="utf-8"))
    w1 = json.load(open(os.path.join(args.out_dir, "worker1.json"), encoding="utf-8"))

    merged = {
        "meta": {
            "optimizer": "AdamW(lr=1e-3, wd=1e-3) + per-epoch CosineAnnealingLR(eta_min=1e-5) + grad_clip=1.0",
            "gpu_count": n_gpus,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        },
        "part_a": {**w0["part_a"], **w1["part_a"]},
        "part_b": {
            "P12-Disjoint": {**w0["part_b"]["P12-Disjoint"], **w1["part_b"]["P12-Disjoint"]},
            "PAM-NoOverlap": w0["part_b"]["PAM-NoOverlap"],
        },
        "paired_part_b": {},
    }

    ref9 = merged["part_a"]["P12-Disjoint"]["Ours-9D"]
    ref14 = merged["part_a"]["P12-Disjoint"]["Ours-14D"]
    merged["part_b"]["P12-Disjoint"]["PreNorm-NoInputLN"] = ref9
    merged["part_b"]["P12-Disjoint"]["Ours-14D-Base"] = ref14
    merged["part_b"]["PAM-NoOverlap"]["Ours-9D-RawTE"] = merged["part_a"]["PAM-NoOverlap"]["Ours-9D"]

    for name, entry in merged["part_b"]["P12-Disjoint"].items():
        if name in ("PreNorm-NoInputLN", "Ours-14D-Base"):
            continue
        is14 = name.startswith("Ours-14D")
        ref = ref14 if is14 else ref9
        a1, b1 = np.array(ref["raw_m1"]), np.array(entry["raw_m1"])
        a2, b2 = np.array(ref["raw_m2"]), np.array(entry["raw_m2"])
        merged["paired_part_b"][name] = {
            "ref": "Ours-14D" if is14 else "Ours-9D",
            "pt_auroc": round(float(ttest_rel(a1, b1).pvalue), 4),
            "pt_auprc": round(float(ttest_rel(a2, b2).pvalue), 4),
        }

    # Difference-in-Differences for 14D vs 9D shuffle drop
    for mode, k9, k14 in [("Joint_dtShuf", "Ours-9D-dtShuf", "Ours-14D-dtShuf"), ("Iso_BranchBShuf", "Ours-9D-BranchBShuf", "Ours-14D-BranchBShuf")]:
        d9 = np.array(ref9["raw_m2"]) - np.array(merged["part_b"]["P12-Disjoint"][k9]["raw_m2"])
        d14 = np.array(ref14["raw_m2"]) - np.array(merged["part_b"]["P12-Disjoint"][k14]["raw_m2"])
        merged["paired_part_b"][f"DiD_{mode}"] = {
            "drop9_mean": round(float(d9.mean()), 2),
            "drop14_mean": round(float(d14.mean()), 2),
            "pt_did": round(float(ttest_rel(d14, d9).pvalue), 4),
        }

    pam_raw = merged["part_a"]["PAM-NoOverlap"]["Ours-9D"]
    pam_nt = merged["part_b"]["PAM-NoOverlap"]["Ours-9D-NormTE"]
    merged["paired_part_b"]["PAM-NormTE"] = {
        "pt_acc": round(float(ttest_rel(pam_nt["raw_m1"], pam_raw["raw_m1"]).pvalue), 4),
        "pt_f1": round(float(ttest_rel(pam_nt["raw_m2"], pam_raw["raw_m2"]).pvalue), 4),
    }

    out_path = os.path.join(args.out_dir, "mbec_revision_calibration_results.json")
    save_json(out_path, merged)
    print(f"[DONE] Saved merged results to {out_path} in {merged['meta']['elapsed_min']} min", flush=True)


if __name__ == "__main__":
    main()
