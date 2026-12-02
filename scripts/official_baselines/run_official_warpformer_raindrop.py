# -*- coding: utf-8 -*-
"""Official GitHub Baseline Verification on Kaggle GPU (Record-Disjoint P12 5-Fold CV).

Runs the verbatim official model classes from:
  1. usail-hkust/t-PatchGNN   (tPatchGNN)
  2. imJiawen/Warpformer      (Hie_Encoder + Classifier, with & without static covariates)
  3. mims-harvard/Raindrop    (Raindrop_v2)

Evaluates on the exact same 5-fold record-disjoint PhysioNet 2012 protocol
(N=11,988, zero overlap, fold-internal train-only standardization, seeds 43..47)
as MomentIntervalFormer, verifies Check 0 Fold-1 parity for Ours-9D, saves
incremental JSON after every fold, and computes paired comparisons against
both Ours-9D and our capacity-matched compact re-implementations.
"""

import json
import math
import os
import subprocess
import sys
import time
import traceback
import types
import zipfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import t as t_dist
from scipy.stats import ttest_rel
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

T_START = time.time()
MAX_TOTAL_MIN = 320.0
SUMMARY_PATH = "/kaggle/working/official_baselines_results.json"
OOF_PATH = "/kaggle/working/official_baselines_oof.npz"
REPO_ROOT = "/tmp/official_repos"
DATA_ROOT = "/tmp/imts_data"

OURS9D_DISJOINT_REF = {
    "raw1": [85.2508, 86.3180, 85.6586, 86.1245, 85.6082],
    "raw2": [51.8854, 56.0818, 50.5195, 56.2935, 55.5818],
    "sec_per_fold": 39.3,
    "params": 106369,
}

COMPACT_REFS = {
    "t-PatchGNN": {
        "raw1": [85.6462, 86.6201, 85.7185, 85.4959, 85.6182],
        "raw2": [48.9573, 54.7189, 51.8121, 52.4730, 53.7513],
        "sec_per_fold": 153.2,
        "params": 100418,
    },
    "Warpformer": {
        "raw1": [83.5044, 84.9192, 83.9038, 83.9625, 82.2959],
        "raw2": [45.4056, 50.6583, 46.9937, 50.2835, 45.6851],
        "sec_per_fold": 187.0,
        "params": 102471,
    },
    "Raindrop": {
        "raw1": [83.1589, 85.5310, 84.3473, 84.8041, 83.7335],
        "raw2": [46.7625, 51.2463, 47.2692, 51.9116, 49.4780],
        "sec_per_fold": 1147.6,
        "params": 96145,
    },
}


def elapsed_min():
    return (time.time() - T_START) / 60.0


def save_summary(summary):
    summary["elapsed_min"] = round(elapsed_min(), 2)
    os.makedirs(os.path.dirname(SUMMARY_PATH), exist_ok=True)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# ---------------------------------------------------------------------------
# Environment Setup & Official Repository Cloning
# ---------------------------------------------------------------------------


def ensure_packages():
    installed = {}
    for pkg, imp in [("einops", "einops"), ("torch_geometric", "torch_geometric")]:
        try:
            mod = __import__(imp)
            installed[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            print(f"[*] Installing missing package: {pkg} ...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
            mod = __import__(imp)
            installed[pkg] = getattr(mod, "__version__", "unknown")
    return installed


def clone_repo(url, dest_dir):
    if not os.path.exists(dest_dir):
        os.makedirs(os.path.dirname(dest_dir), exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", url, dest_dir], check=True)
    sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=dest_dir).decode().strip()
    return sha


def setup_official_repos():
    os.makedirs(REPO_ROOT, exist_ok=True)
    repos = {
        "Raindrop": clone_repo("https://github.com/mims-harvard/Raindrop.git", os.path.join(REPO_ROOT, "Raindrop")),
        "t-PatchGNN": clone_repo("https://github.com/usail-hkust/t-PatchGNN.git", os.path.join(REPO_ROOT, "t-PatchGNN")),
        "Warpformer": clone_repo("https://github.com/imJiawen/Warpformer.git", os.path.join(REPO_ROOT, "Warpformer")),
    }
    return repos


# ---------------------------------------------------------------------------
# Data Pipeline (Exact Parity with public_release & push_m3_raindrop)
# ---------------------------------------------------------------------------


def ensure_p12():
    repo_dir = os.path.join(REPO_ROOT, "Raindrop")
    dpath = os.path.join(repo_dir, "P12data")
    pt_file = os.path.join(dpath, "processed_data", "PTdict_list.npy")
    if not os.path.exists(pt_file):
        for s in ("set-a", "set-b", "set-c"):
            sdir = os.path.join(dpath, "rawdata", s)
            zpath = os.path.join(sdir, f"{s}.zip")
            if os.path.exists(zpath):
                with zipfile.ZipFile(zpath, "r") as zf:
                    zf.extractall(sdir)
            for r, _, fs in os.walk(sdir):
                for fn in fs:
                    if fn.endswith(".txt") and r != sdir:
                        os.replace(os.path.join(r, fn), os.path.join(sdir, fn))
        ps_dir = os.path.join(dpath, "process_scripts")
        subprocess.run(["python", "ParseData.py"], cwd=ps_dir, check=True)
        subprocess.run(["python", "IrregularSampling.py"], cwd=ps_dir, check=False)
        subprocess.run(["python", "remove_outliers.py"], cwd=ps_dir, check=True)
    return dpath


def build_p12_disjoint_cache(cache=os.path.join(DATA_ROOT, "p12_all_cache.npz")):
    if os.path.exists(cache):
        d = np.load(cache)
        return d["X"], d["M"], d["T"], d["S"], d["y"]
    base = ensure_p12()
    pdict = np.load(os.path.join(base, "processed_data", "PTdict_list.npy"), allow_pickle=True)
    outcomes = np.load(os.path.join(base, "processed_data", "arr_outcomes.npy"), allow_pickle=True)
    y = outcomes[:, -1].astype(np.int64) if outcomes.ndim == 2 else outcomes.astype(np.int64)
    n_samples = len(pdict)
    t_len, f_dim = pdict[0]["arr"].shape
    d_stat = len(pdict[0]["extended_static"])
    x_arr = np.zeros((n_samples, t_len, f_dim), dtype=np.float32)
    t_arr = np.zeros((n_samples, t_len), dtype=np.float32)
    s_arr = np.zeros((n_samples, d_stat), dtype=np.float32)
    for k in range(n_samples):
        rec = pdict[k]
        x_arr[k] = rec["arr"]
        t_arr[k] = np.asarray(rec["time"], dtype=np.float32).reshape(-1)[:t_len]
        s_arr[k] = rec["extended_static"]
    m_arr = (x_arr != 0.0).astype(np.float32)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, X=x_arr, M=m_arr, T=t_arr, S=s_arr, y=y)
    return x_arr, m_arr, t_arr, s_arr, y


def _standardize_splits(Xtr, Mtr, Ttr, Str, ytr, Xva, Mva, Tva, Sva, yva, Xte, Mte, Tte, Ste, yte):
    obs_cnt = np.maximum(Mtr.sum(axis=(0, 1)), 1.0)
    mf = (Xtr * Mtr).sum(axis=(0, 1)) / obs_cnt
    stdf = np.sqrt((((Xtr - mf) * Mtr) ** 2).sum(axis=(0, 1)) / obs_cnt)
    stdf = np.where(stdf < 1e-6, 1.0, stdf)
    has_s = Str.shape[-1] > 0
    if has_s:
        ms, ss = Str.mean(axis=0), Str.std(axis=0)
        ss = np.where(ss < 1e-6, 1.0, ss)

    def norm(Xa, Ma, Sa):
        Xn = np.nan_to_num(np.where(Ma > 0, (Xa - mf) / stdf, 0.0).astype(np.float32), 0.0)
        Sn = np.nan_to_num(((Sa - ms) / ss).astype(np.float32), 0.0) if has_s else Sa
        return Xn, Ma, Sn

    Xtr, Mtr, Str = norm(Xtr, Mtr, Str)
    Xva, Mva, Sva = norm(Xva, Mva, Sva)
    Xte, Mte, Ste = norm(Xte, Mte, Ste)
    return (Xtr, Mtr, Ttr, Str, ytr), (Xva, Mva, Tva, Sva, yva), (Xte, Mte, Tte, Ste, yte), Xtr.shape[-1], Str.shape[-1]


def _disjoint_5fold_indices(y, split_idx_1based):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(y)), y))
    trainval_idx, ite = folds[split_idx_1based - 1]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=42 + split_idx_1based)
    tr_rel, va_rel = next(sss.split(np.zeros(len(trainval_idx)), y[trainval_idx]))
    return trainval_idx[tr_rel], trainval_idx[va_rel], ite


def load_p12_disjoint(split_idx_1based):
    X, M, T, S, y = build_p12_disjoint_cache()
    itr, iva, ite = _disjoint_5fold_indices(y, split_idx_1based)
    return _standardize_splits(
        X[itr], M[itr], T[itr], S[itr], y[itr],
        X[iva], M[iva], T[iva], S[iva], y[iva],
        X[ite], M[ite], T[ite], S[ite], y[ite],
    )


# ---------------------------------------------------------------------------
# Ours-9D Definition (For Check 0 Fold-1 Parity Verification)
# ---------------------------------------------------------------------------


class ContinuousTimeEncoding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        half = d_model // 2
        div = torch.exp(torch.arange(0, half, dtype=torch.float32) * (-math.log(10000.0) / max(half, 1)))
        self.register_buffer("div", div, persistent=False)

    def forward(self, t):
        ang = t.unsqueeze(-1) * self.div.view(*([1] * t.ndim), -1)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class MomentIntervalFormer9D(nn.Module):
    def __init__(self, d_inp, d_stat, num_classes=1, d_model=64, d_c=48, n_heads=4, n_layers=2, dropout=0.2):
        super().__init__()
        self.has_stat = d_stat > 0
        self.val_proj = nn.Linear(d_inp * 2, d_model)
        self.time_enc = ContinuousTimeEncoding(d_model)
        self.drop = nn.Dropout(dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

        self.mom_proj = nn.Sequential(nn.Linear(9, d_c), nn.LayerNorm(d_c), nn.GELU())
        self.rel_gate = nn.Linear(9, d_c)
        self.chan_embed = nn.Parameter(torch.zeros(1, d_inp, d_c))
        self.chan_attn = nn.TransformerEncoderLayer(
            d_model=d_c, nhead=4, dim_feedforward=d_c * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.chan_norm = nn.LayerNorm(d_c)
        self.chan_pool = nn.Linear(d_c, 1, bias=False)

        self.stat_proj = nn.Sequential(nn.Linear(d_stat, 32), nn.GELU(), nn.Dropout(dropout)) if self.has_stat else None
        in_head = d_model + d_c * 2 + (32 if self.has_stat else 0)
        self.head = nn.Sequential(
            nn.Linear(in_head, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, num_classes)
        )

    @staticmethod
    def compute_9d_descriptors(x, m, t, step_valid):
        with torch.amp.autocast("cuda", enabled=False):
            xf, mf, tf = x.float(), m.float(), t.float()
            B, T, C = xf.shape
            cnt = mf.sum(dim=1)
            has1 = cnt > 0.5
            has2 = cnt > 1.5
            denom = cnt.clamp(min=1.0)
            obs_rate = cnt / float(T)
            log_cnt = torch.log1p(cnt) / math.log1p(float(T))
            obs_mean = (xf * mf).sum(dim=1) / denom
            diff_x = (xf - obs_mean.unsqueeze(1)) * mf
            var_x = (diff_x ** 2).sum(dim=1) / denom
            obs_std = torch.sqrt(var_x.clamp(min=0.0) + 1e-6) * has1.float()
            obs_min = torch.where(has1, torch.where(mf > 0.5, xf, 1e9).min(dim=1).values, 0.0)
            obs_max = torch.where(has1, torch.where(mf > 0.5, xf, -1e9).max(dim=1).values, 0.0)
            idx = torch.arange(T, device=xf.device, dtype=torch.long).view(1, T, 1).expand(B, T, C)
            idx_last = torch.where(mf > 0.5, idx, -1).max(dim=1).values.clamp(min=0)
            idx_first = torch.where(mf > 0.5, idx, T).min(dim=1).values.clamp(max=T - 1)
            t_exp = tf.unsqueeze(-1).expand(B, T, C)
            last_val = torch.where(has1, xf.gather(1, idx_last.unsqueeze(1)).squeeze(1), 0.0)
            t_last = t_exp.gather(1, idx_last.unsqueeze(1)).squeeze(1)
            t_first = t_exp.gather(1, idx_first.unsqueeze(1)).squeeze(1)
            t_end = torch.where(step_valid, tf, 0.0).max(dim=1).values.clamp(min=1.0).unsqueeze(1)
            recency = torch.where(has1, (t_end - t_last) / t_end, 1.0).clamp(0.0, 1.0)
            obs_span = torch.where(has2, (t_last - t_first) / t_end, 0.0).clamp(0.0, 1.0)
            return torch.stack([obs_rate, log_cnt, obs_mean, obs_std, obs_min, obs_max, last_val, recency, obs_span], dim=-1)

    def forward(self, x, m, t, s):
        sv = m.sum(dim=-1) > 0
        if (~sv.any(dim=-1)).any():
            sv = sv.clone()
            sv[~sv.any(dim=-1), 0] = True
        h = self.drop(self.val_proj(torch.cat([x, m], dim=-1)) + self.time_enc(t))
        h = self.norm(self.encoder(h, src_key_padding_mask=~sv))
        w = sv.unsqueeze(-1).to(h.dtype)
        h_temp = (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        desc = self.compute_9d_descriptors(x, m, t, sv).to(h.dtype)
        zc = (self.mom_proj(desc) + self.chan_embed) * torch.sigmoid(self.rel_gate(desc))
        zc = self.chan_norm(self.chan_attn(zc))
        cw = torch.softmax(self.chan_pool(zc).float(), dim=1).to(zc.dtype)
        h_attn = (zc * cw).sum(dim=1)
        obs_c = (m.sum(dim=1) > 0.5).unsqueeze(-1).to(zc.dtype)
        h_mean = (zc * obs_c).sum(dim=1) / obs_c.sum(dim=1).clamp(min=1.0)
        feats = [h_temp, h_attn, h_mean]
        if self.has_stat:
            feats.append(self.stat_proj(s))
        return self.head(torch.cat(feats, dim=-1)).squeeze(-1)


def run_check0_ours9d(device):
    tr, va, te, di, ds = load_p12_disjoint(1)
    seed_everything(43)
    mdl = MomentIntervalFormer9D(di, ds).to(device)
    ytr = tr[4]
    tr_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in tr]), batch_size=128, shuffle=True)
    va_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in va]), batch_size=256, shuffle=False)
    te_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in te]), batch_size=256, shuffle=False)
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-5)
    pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    def _eval(ld):
        mdl.eval()
        ps, ys = [], []
        with torch.no_grad():
            for xb, mb, tb, sb, yb in ld:
                xb, mb, tb, sb = xb.to(device), mb.to(device), tb.to(device), sb.to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    logits = mdl(xb, mb, tb, sb)
                ps.append(torch.sigmoid(logits.float()).cpu().numpy())
                ys.append(yb.numpy())
        p = np.concatenate(ps)
        y = np.concatenate(ys)
        return roc_auc_score(y, p) * 100.0, average_precision_score(y, p) * 100.0

    best_v, best_st = -1.0, None
    t0 = time.time()
    for _ in range(20):
        mdl.train()
        for xb, mb, tb, sb, yb in tr_ld:
            xb, mb, tb, sb = xb.to(device), mb.to(device), tb.to(device), sb.to(device)
            yb = yb.float().to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                loss = crit(mdl(xb, mb, tb, sb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()
        v1, _ = _eval(va_ld)
        if v1 > best_v:
            best_v = v1
            best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
    mdl.load_state_dict(best_st)
    t1, t2 = _eval(te_ld)
    sec = time.time() - t0
    return {
        "params": count_params(mdl),
        "auroc": round(float(t1), 4),
        "ref_auroc": 85.2508,
        "diff_auroc": round(float(t1 - 85.2508), 4),
        "auprc": round(float(t2), 4),
        "ref_auprc": 51.8854,
        "diff_auprc": round(float(t2 - 51.8854), 4),
        "sec": round(sec, 1),
    }


# ---------------------------------------------------------------------------
# Metrics & Paired Statistics
# ---------------------------------------------------------------------------


def compute_metrics(y_true, probs):
    auroc = roc_auc_score(y_true, probs) * 100.0
    auprc = average_precision_score(y_true, probs) * 100.0
    brier = brier_score_loss(y_true, np.clip(probs, 0.0, 1.0))
    return auroc, auprc, brier


def summarize_5fold(vals1, vals2, briers):
    a1 = np.array(vals1, dtype=np.float64)
    a2 = np.array(vals2, dtype=np.float64)
    ab = np.array(briers, dtype=np.float64)
    n = len(a1)
    if n >= 2:
        tc = float(t_dist.ppf(0.975, df=n - 1))
        m1, s1 = float(a1.mean()), float(a1.std(ddof=1))
        m2, s2 = float(a2.mean()), float(a2.std(ddof=1))
        mb, sb = float(ab.mean()), float(ab.std(ddof=1))
        c1, c2 = tc * s1 / math.sqrt(n), tc * s2 / math.sqrt(n)
    else:
        m1, s1, c1 = float(a1.mean()), 0.0, 0.0
        m2, s2, c2 = float(a2.mean()), 0.0, 0.0
        mb, sb = float(ab.mean()), 0.0
    return {
        "n_folds": n,
        "raw1": [round(float(x), 4) for x in a1],
        "raw2": [round(float(x), 4) for x in a2],
        "raw_brier": [round(float(x), 5) for x in ab],
        "m1": round(m1, 2),
        "s1": round(s1, 2),
        "ci1": [round(m1 - c1, 2), round(m1 + c1, 2)],
        "m2": round(m2, 2),
        "s2": round(s2, 2),
        "ci2": [round(m2 - c2, 2), round(m2 + c2, 2)],
        "brier_mean": round(mb, 4),
        "brier_std": round(sb, 4),
    }


def paired_compare(ref_name, ref_raw1, ref_raw2, raw1, raw2):
    n = len(raw1)
    if n < 2:
        return {"note": f"only {n} fold(s) completed"}
    r1 = np.array(ref_raw1[:n], dtype=np.float64)
    r2 = np.array(ref_raw2[:n], dtype=np.float64)
    b1 = np.array(raw1, dtype=np.float64)
    b2 = np.array(raw2, dtype=np.float64)
    d1 = r1 - b1
    d2 = r2 - b2
    return {
        "vs": ref_name,
        "delta_auroc": round(float(d1.mean()), 4),
        "pt_auroc": round(float(ttest_rel(r1, b1).pvalue), 6),
        "d_auroc": round(float(d1.mean() / max(d1.std(ddof=1), 1e-12)), 2),
        "delta_auprc": round(float(d2.mean()), 4),
        "pt_auprc": round(float(ttest_rel(r2, b2).pvalue), 6),
        "d_auprc": round(float(d2.mean() / max(d2.std(ddof=1), 1e-12)), 2),
    }


# ---------------------------------------------------------------------------
# Block 1: Official usail-hkust/t-PatchGNN
# ---------------------------------------------------------------------------


def build_official_tpatchgnn_cls(d_stat, device):
    tp_root = os.path.join(REPO_ROOT, "t-PatchGNN")
    tp_pkg = os.path.join(tp_root, "tPatchGNN")
    for p in (tp_root, tp_pkg):
        if p not in sys.path:
            sys.path.insert(0, p)

    from model.tPatchGNN import tPatchGNN

    args = SimpleNamespace(
        device=device,
        hid_dim=64,
        ndim=36,
        npatch=6,
        nlayer=1,
        te_dim=10,
        nhead=1,
        tf_layer=1,
        node_dim=10,
        hop=1,
        outlayer="Linear",
    )
    backbone = tPatchGNN(args).to(device)

    class OfficialTPatchGNNClassifier(nn.Module):
        def __init__(self, core, d_s, hid_dim=64, dropout=0.2):
            super().__init__()
            self.core = core
            self.npatch = core.M
            self.ndim = core.N
            self.has_stat = d_s > 0
            self.stat_proj = (
                nn.Sequential(nn.Linear(d_s, 32), nn.GELU(), nn.Dropout(dropout)) if self.has_stat else None
            )
            in_dim = hid_dim * 2 + (32 if self.has_stat else 0)
            self.head = nn.Sequential(
                nn.Linear(in_dim, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )

        @staticmethod
        def pack_patches(xb, mb, tb, npatch=6):
            B, T, N = xb.shape
            t_norm = torch.clamp(tb / 2880.0, 0.0, 1.0)
            patch_masks = []
            for p in range(npatch):
                st = float(p) / float(npatch)
                ed = float(p + 1) / float(npatch)
                if p == npatch - 1:
                    in_bin = (t_norm >= st) & (t_norm <= ed)
                else:
                    in_bin = (t_norm >= st) & (t_norm < ed)
                patch_masks.append(mb * in_bin.unsqueeze(-1).float())
            pm = torch.stack(patch_masks, dim=1)  # (B, M, T, N)
            pm_perm = pm.permute(0, 1, 3, 2)  # (B, M, N, T)
            max_len = max(int(pm_perm.sum(dim=-1).max().item()), 1)

            idx_t = torch.arange(T, device=xb.device, dtype=torch.long).view(1, 1, 1, T)
            sort_key = torch.where(pm_perm > 0.5, idx_t, T + 1)
            gather_idx = sort_key.topk(max_len, dim=-1, largest=False).indices  # (B, M, N, L)

            x_exp = xb.permute(0, 2, 1).unsqueeze(1).expand(B, npatch, N, T)
            t_exp = t_norm.unsqueeze(1).unsqueeze(2).expand(B, npatch, N, T)

            m_p = pm_perm.gather(-1, gather_idx)
            x_p = x_exp.gather(-1, gather_idx) * m_p
            t_p = t_exp.gather(-1, gather_idx) * m_p

            return (
                x_p.permute(0, 1, 3, 2).contiguous(),
                t_p.permute(0, 1, 3, 2).contiguous(),
                m_p.permute(0, 1, 3, 2).contiguous(),
            )

        def forward(self, x, m, t, s):
            x_p, t_p, m_p = self.pack_patches(x.float(), m.float(), t.float(), self.npatch)
            B, M, L_in, N = x_p.shape
            self.core.batch_size = B
            xf = x_p.permute(0, 3, 1, 2).reshape(-1, L_in, 1)
            tf = t_p.permute(0, 3, 1, 2).reshape(-1, L_in, 1)
            mf = m_p.permute(0, 3, 1, 2).reshape(-1, L_in, 1)
            te_his = self.core.LearnableTE(tf)
            x_in = torch.cat([xf, te_his], dim=-1)
            h = self.core.IMTS_Model(x_in, mf)  # (B, N, hid_dim)
            feats = [h.mean(dim=1), h.max(dim=1).values]
            if self.has_stat:
                feats.append(self.stat_proj(s.float()))
            return self.head(torch.cat(feats, dim=-1)).squeeze(-1)

    return OfficialTPatchGNNClassifier(backbone, d_stat, hid_dim=64, dropout=0.2).to(device)


def run_tpatchgnn_fold(tr, va, te, di, ds, device, epochs=20, bs=32, lr=1e-3):
    mdl = build_official_tpatchgnn_cls(ds, device)
    n_params_total = count_params(mdl)
    n_params_core = count_params(mdl.core)
    ytr = tr[4]
    tr_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in tr]), batch_size=bs, shuffle=True)
    va_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in va]), batch_size=bs * 2, shuffle=False)
    te_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in te]), batch_size=bs * 2, shuffle=False)

    opt = torch.optim.Adam(mdl.parameters(), lr=lr)
    pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))

    def _eval(ld):
        mdl.eval()
        ps, ys = [], []
        with torch.no_grad():
            for xb, mb, tb, sb, yb in ld:
                logits = mdl(xb.to(device), mb.to(device), tb.to(device), sb.to(device))
                ps.append(torch.sigmoid(logits.float()).cpu().numpy())
                ys.append(yb.numpy())
        p = np.concatenate(ps)
        y = np.concatenate(ys)
        return p, y

    best_v, best_st = -1.0, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        mdl.train()
        for xb, mb, tb, sb, yb in tr_ld:
            opt.zero_grad(set_to_none=True)
            loss = crit(mdl(xb.to(device), mb.to(device), tb.to(device), sb.to(device)), yb.float().to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
        pv, yv = _eval(va_ld)
        v1 = roc_auc_score(yv, pv) * 100.0
        if v1 > best_v:
            best_v = v1
            best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
    mdl.load_state_dict(best_st)
    pte, yte = _eval(te_ld)
    t1, t2, br = compute_metrics(yte, pte)
    return best_v, t1, t2, br, time.time() - t0, pte, n_params_total, n_params_core


# ---------------------------------------------------------------------------
# Block 2: Official imJiawen/Warpformer
# ---------------------------------------------------------------------------


def compute_warpformer_tau(tp_np, mask_np):
    """Exact vectorized equivalent of Warpformer Dataset_MM.py::cal_tau (returns [N, L, K])."""
    t_norm = np.clip(tp_np / 2880.0, 0.0, 1.0).astype(np.float32)
    b, l, k = mask_np.shape
    tmp = mask_np * t_norm[:, :, None]
    new_mask = mask_np.copy()
    new_mask[:, 0, :] = 1.0
    tmp[new_mask == 0] = np.nan
    flat = tmp.transpose(1, 0, 2).reshape(l, b * k)
    filled = pd.DataFrame(flat).ffill().to_numpy(dtype=np.float32)
    tmp = filled.reshape(l, b, k).transpose(1, 0, 2)
    tmp[:, 1:, :] -= tmp[:, :-1, :]
    return np.nan_to_num(tmp * mask_np, 0.0).astype(np.float32)


def build_official_warpformer(d_stat, device, use_static=False):
    wf_root = os.path.join(REPO_ROOT, "Warpformer")
    if wf_root not in sys.path:
        sys.path.insert(0, wf_root)
    from warpformer.Models import Classifier, Hie_Encoder

    opt = SimpleNamespace(
        device=device,
        task="physio",
        num_types=36,
        n_classes=2,
        d_model=64,
        d_inner_hid=64,
        d_k=8,
        d_v=8,
        n_head=1,
        n_layers=3,
        dropout=0.0,
        warp_num=[0, 14, 72],
        hourly=False,
        nonneg_trans="sigmoid",
        input_only=False,
        dec_only=False,
        remove_rep=None,
        warpfunc="l2",
        warpact="relu",
        only_down=False,
        full_attn=False,
    )
    enc = Hie_Encoder(
        opt=opt,
        num_types=36,
        d_model=64,
        d_inner=64,
        n_layers=3,
        n_head=1,
        d_k=8,
        d_v=8,
        dropout=0.0,
    ).to(device)

    if not use_static:
        clf = Classifier(64, 36, 2).to(device)

        class WarpformerOfficialWrapper(nn.Module):
            def __init__(self, encoder, classifier):
                super().__init__()
                self.encoder = encoder
                self.classifier = classifier

            def forward(self, xb, mb, tp_norm, taub, sb):
                valid_steps = mb.sum(dim=(0, 2)) > 0
                if valid_steps.any():
                    lmax = int(torch.where(valid_steps)[0].max().item()) + 1
                else:
                    lmax = 1
                z0 = self.encoder(tp_norm[:, :lmax], xb[:, :lmax], mb[:, :lmax], tau=taub[:, :lmax])
                return self.classifier(z0)

        return WarpformerOfficialWrapper(enc, clf).to(device)

    class WarpformerOfficialWithStatic(nn.Module):
        def __init__(self, encoder, d_s):
            super().__init__()
            self.encoder = encoder
            self.stat_proj = nn.Sequential(nn.Linear(d_s, 32), nn.GELU())
            self.cls = nn.Linear(64 + 32, 2)

        def forward(self, xb, mb, tp_norm, taub, sb):
            valid_steps = mb.sum(dim=(0, 2)) > 0
            if valid_steps.any():
                lmax = int(torch.where(valid_steps)[0].max().item()) + 1
            else:
                lmax = 1
            z0 = self.encoder(tp_norm[:, :lmax], xb[:, :lmax], mb[:, :lmax], tau=taub[:, :lmax])
            return self.cls(torch.cat([z0, self.stat_proj(sb.float())], dim=-1))

    return WarpformerOfficialWithStatic(enc, d_stat).to(device)


def run_warpformer_fold(tr, va, te, di, ds, device, use_static=False, epochs=20, bs=32, lr=1e-3):
    def _prep_ds(split_tuple):
        X, M, T, S, y = split_tuple
        tp_norm = np.clip(T / 2880.0, 0.0, 1.0).astype(np.float32)
        tau = compute_warpformer_tau(T, M)
        return TensorDataset(
            torch.from_numpy(X),
            torch.from_numpy(M),
            torch.from_numpy(tp_norm),
            torch.from_numpy(tau),
            torch.from_numpy(S),
            torch.from_numpy(y),
        )

    tr_ds = _prep_ds(tr)
    va_ds = _prep_ds(va)
    te_ds = _prep_ds(te)

    def _run_with_bs(eff_bs):
        accum = max(1, bs // eff_bs)
        mdl = build_official_warpformer(ds, device, use_static=use_static)
        n_params = count_params(mdl)
        n_enc = count_params(mdl.encoder)
        tr_ld = DataLoader(tr_ds, batch_size=eff_bs, shuffle=True)
        va_ld = DataLoader(va_ds, batch_size=max(eff_bs * 2, 32), shuffle=False)
        te_ld = DataLoader(te_ds, batch_size=max(eff_bs * 2, 32), shuffle=False)

        opt = torch.optim.Adam(mdl.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-5, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
        ytr = tr[4]
        pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
        crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], device=device))

        def _eval(ld):
            mdl.eval()
            ps, ys = [], []
            with torch.no_grad():
                for xb, mb, tpb, taub, sb, yb in ld:
                    logits = mdl(xb.to(device), mb.to(device), tpb.to(device), taub.to(device), sb.to(device))
                    pr = torch.softmax(logits.float(), dim=-1)[:, 1]
                    ps.append(pr.cpu().numpy())
                    ys.append(yb.numpy())
            return np.concatenate(ps), np.concatenate(ys)

        best_v, best_st = -1.0, None
        t0 = time.time()
        for ep in range(1, epochs + 1):
            mdl.train()
            opt.zero_grad(set_to_none=True)
            for bi, (xb, mb, tpb, taub, sb, yb) in enumerate(tr_ld):
                logits = mdl(xb.to(device), mb.to(device), tpb.to(device), taub.to(device), sb.to(device))
                loss = crit(logits, yb.long().to(device)) / float(accum)
                loss.backward()
                if (bi + 1) % accum == 0 or (bi + 1) == len(tr_ld):
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            sched.step()
            pv, yv = _eval(va_ld)
            v1 = roc_auc_score(yv, pv) * 100.0
            if v1 > best_v:
                best_v = v1
                best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        mdl.load_state_dict(best_st)
        pte, yte = _eval(te_ld)
        t1, t2, br = compute_metrics(yte, pte)
        return best_v, t1, t2, br, time.time() - t0, pte, n_params, n_enc, eff_bs

    try:
        return _run_with_bs(bs)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("  [WARN] Warpformer CUDA OOM at bs=32; falling back to bs=16 with 2x grad accumulation", flush=True)
        return _run_with_bs(16)


# ---------------------------------------------------------------------------
# Block 3: Official mims-harvard/Raindrop (Raindrop_v2)
# ---------------------------------------------------------------------------


def prepare_official_raindrop_module():
    rd_code_dir = os.path.join(REPO_ROOT, "Raindrop", "code")
    if rd_code_dir not in sys.path:
        sys.path.insert(0, rd_code_dir)

    # Pure-PyTorch compatibility shims for optional C++ extensions if missing
    try:
        import torch_sparse  # noqa: F401
    except ImportError:
        m_sp = types.ModuleType("torch_sparse")

        class _DummySparseTensor:
            pass

        m_sp.SparseTensor = _DummySparseTensor
        sys.modules["torch_sparse"] = m_sp

    try:
        import torch_scatter  # noqa: F401
    except ImportError:
        from torch_geometric.utils import scatter as pyg_scatter

        m_sc = types.ModuleType("torch_scatter")

        def _scatter_compat(src, index, dim=0, out=None, dim_size=None, reduce="sum"):
            r = "sum" if reduce == "add" else reduce
            return pyg_scatter(src, index, dim=dim, dim_size=dim_size, reduce=r)

        def _unused(*args, **kwargs):
            raise NotImplementedError("Not needed by Raindrop Ob_propagation")

        m_sc.scatter = _scatter_compat
        m_sc.gather_csr = _unused
        m_sc.segment_csr = _unused
        sys.modules["torch_scatter"] = m_sc

    # Patch Windows-only os.add_dll_directory lines & uint8 indexing in cloned Linux copy
    models_rd_path = os.path.join(rd_code_dir, "models_rd.py")
    with open(models_rd_path, "r", encoding="utf-8") as f:
        src_txt = f.read()
    patched = src_txt.replace(
        "os.add_dll_directory(", "# patched for Linux: os.add_dll_directory("
    ).replace(
        "adj[torch.eye(self.d_inp).byte()] = 1",
        "adj[torch.eye(self.d_inp).bool()] = 1",
    )
    if patched != src_txt:
        with open(models_rd_path, "w", encoding="utf-8") as f:
            f.write(patched)

    from models_rd import Raindrop_v2

    return Raindrop_v2


def build_official_raindrop(Raindrop_v2, device):
    global_structure = torch.ones(36, 36, device=device)
    mdl = Raindrop_v2(
        d_inp=36,
        d_model=36 * 4,
        nhead=2,
        nhid=2 * 36 * 4,
        nlayers=2,
        dropout=0.2,
        max_len=215,
        d_static=9,
        MAX=100,
        perc=0.5,
        aggreg="mean",
        n_classes=2,
        global_structure=global_structure,
        sensor_wise_mask=False,
        static=True,
    ).to(device)
    return mdl


def run_raindrop_fold(Raindrop_v2, tr, va, te, device, epochs=20, bs=128, lr=1e-4):
    mdl = build_official_raindrop(Raindrop_v2, device)
    n_params = count_params(mdl)

    def _to_rd_ds(split_tuple):
        X, M, T, S, y = split_tuple
        lengths = np.maximum((M.sum(axis=-1) > 0).sum(axis=1), 1).astype(np.int64)
        src = np.concatenate([X, M], axis=-1).astype(np.float32)  # [N, T, 72]
        t_hr = (T / 60.0).astype(np.float32)  # [N, T]
        return TensorDataset(
            torch.from_numpy(src),
            torch.from_numpy(S.astype(np.float32)),
            torch.from_numpy(t_hr),
            torch.from_numpy(lengths),
            torch.from_numpy(y.astype(np.int64)),
        )

    tr_ld = DataLoader(_to_rd_ds(tr), batch_size=bs, shuffle=True)
    va_ld = DataLoader(_to_rd_ds(va), batch_size=bs, shuffle=False)
    te_ld = DataLoader(_to_rd_ds(te), batch_size=bs, shuffle=False)

    opt = torch.optim.Adam(mdl.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.1, patience=1, threshold=0.0001, threshold_mode="rel", min_lr=1e-8
    )
    ytr = tr[4]
    pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], device=device))

    def _eval(ld):
        mdl.eval()
        ps, ys = [], []
        with torch.no_grad():
            for srcb, sb, tb, lenb, yb in ld:
                src_t = srcb.permute(1, 0, 2).to(device)
                t_t = tb.permute(1, 0).to(device)
                out, _, _ = mdl(src_t, sb.to(device), t_t, lenb.to(device))
                pr = torch.softmax(out.float(), dim=-1)[:, 1]
                ps.append(pr.cpu().numpy())
                ys.append(yb.numpy())
        return np.concatenate(ps), np.concatenate(ys)

    best_v, best_st = -1.0, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        mdl.train()
        for srcb, sb, tb, lenb, yb in tr_ld:
            src_t = srcb.permute(1, 0, 2).to(device)
            t_t = tb.permute(1, 0).to(device)
            opt.zero_grad(set_to_none=True)
            out, _, _ = mdl(src_t, sb.to(device), t_t, lenb.to(device))
            loss = crit(out, yb.to(device))
            loss.backward()
            opt.step()
        pv, yv = _eval(va_ld)
        v1 = roc_auc_score(yv, pv) * 100.0
        sched.step(v1)
        if v1 > best_v:
            best_v = v1
            best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        if ep in (1, 10, 20):
            print(f"    [Raindrop_v2 ep {ep:2d}/20] Val={v1:.2f}% ({time.time()-ep_t0:.1f}s)", flush=True)
    mdl.load_state_dict(best_st)
    pte, yte = _eval(te_ld)
    t1, t2, br = compute_metrics(yte, pte)
    return best_v, t1, t2, br, time.time() - t0, pte, n_params


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def finalize_model_block(name, fold_records, oof_probs_list, n_params, extra_meta, summary, oof_dict, compact_key):
    m1_l = [r["auroc"] for r in fold_records]
    m2_l = [r["auprc"] for r in fold_records]
    br_l = [r["brier"] for r in fold_records]
    t_l = [r["sec"] for r in fold_records]
    res = summarize_5fold(m1_l, m2_l, br_l)
    res["params"] = n_params
    res["sec_per_fold"] = round(float(np.mean(t_l)), 1)
    res.update(extra_meta)
    res["vs_ours9d"] = paired_compare("Ours-9D", OURS9D_DISJOINT_REF["raw1"], OURS9D_DISJOINT_REF["raw2"], m1_l, m2_l)
    if compact_key in COMPACT_REFS:
        cref = COMPACT_REFS[compact_key]
        res["vs_compact"] = paired_compare(f"{compact_key}-Compact", cref["raw1"], cref["raw2"], m1_l, m2_l)
    summary["models"][name] = res
    if len(oof_probs_list) == 5:
        oof_dict[name] = np.concatenate(oof_probs_list, axis=0)
        np.savez_compressed(OOF_PATH, **oof_dict)
    save_summary(summary)
    print(
        f"--> [{name}] folds={res['n_folds']}/5 | params={n_params:,} | "
        f"AUROC={res['m1']}±{res['s1']} | AUPRC={res['m2']}±{res['s2']} | "
        f"Brier={res['brier_mean']:.4f} | {res['sec_per_fold']}s/fold",
        flush=True,
    )
    if "pt_auprc" in res["vs_ours9d"]:
        print(
            f"    vs Ours-9D: dAUROC={res['vs_ours9d']['delta_auroc']:+.2f}% (p={res['vs_ours9d']['pt_auroc']:.4f}), "
            f"dAUPRC={res['vs_ours9d']['delta_auprc']:+.2f}% (p={res['vs_ours9d']['pt_auprc']:.4f})",
            flush=True,
        )


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[*] Official Baselines Benchmark started | Device: {dev} ({gpu_name}) | torch={torch.__version__}", flush=True)

    pkg_versions = ensure_packages()
    repo_shas = setup_official_repos()
    print(f"[*] Packages: {pkg_versions} | Official repo SHAs: {repo_shas}", flush=True)

    summary = {
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "packages": pkg_versions,
        "repo_shas": repo_shas,
        "references": {"Ours-9D": OURS9D_DISJOINT_REF, "compact_baselines": COMPACT_REFS},
        "check0_parity_fold1": {},
        "folds_in_progress": {},
        "models": {},
        "errors": {},
    }
    save_summary(summary)
    oof_dict = {}

    # Check 0: Exact Fold-1 parity check on Ours-9D
    print("\n=== Check 0: Fold-1 Disjoint P12 Parity Check (Ours-9D) ===", flush=True)
    chk0 = run_check0_ours9d(dev)
    summary["check0_parity_fold1"] = chk0
    save_summary(summary)
    print(
        f"  [Parity F1 | Ours-9D] AUROC={chk0['auroc']:.4f} (ref {chk0['ref_auroc']}, diff {chk0['diff_auroc']:+.4f}) | "
        f"AUPRC={chk0['auprc']:.4f} (ref {chk0['ref_auprc']}, diff {chk0['diff_auprc']:+.4f}) | {chk0['sec']}s",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Block 1: Official t-PatchGNN (usail-hkust/t-PatchGNN)
    # ------------------------------------------------------------------
    bname = "t-PatchGNN-Official"
    try:
        print(f"\n=== Block 1: {bname} (usail-hkust/t-PatchGNN @ {repo_shas['t-PatchGNN']}) ===", flush=True)
        # 1-batch smoke test
        tr1, _, _, di, ds = load_p12_disjoint(1)
        m_smk = build_official_tpatchgnn_cls(ds, dev)
        out_smk = m_smk(
            torch.from_numpy(tr1[0][:4]).to(dev),
            torch.from_numpy(tr1[1][:4]).to(dev),
            torch.from_numpy(tr1[2][:4]).to(dev),
            torch.from_numpy(tr1[3][:4]).to(dev),
        )
        out_smk.sum().backward()
        del m_smk, out_smk
        torch.cuda.empty_cache()

        records, oof_ps, n_par, n_core = [], [], None, None
        summary["folds_in_progress"][bname] = records
        for sp in range(1, 6):
            if elapsed_min() > MAX_TOTAL_MIN:
                print(f"  [Budget] Stopping {bname} before fold {sp} ({elapsed_min():.1f}m)", flush=True)
                break
            tr, va, te, di, ds = load_p12_disjoint(sp)
            seed_everything(42 + sp)
            bv, t1, t2, br, sec, pte, n_par, n_core = run_tpatchgnn_fold(tr, va, te, di, ds, dev)
            records.append(
                {
                    "fold": sp, "seed": 42 + sp, "val_auroc": round(bv, 4),
                    "auroc": round(t1, 4), "auprc": round(t2, 4), "brier": round(br, 5), "sec": round(sec, 1),
                }
            )
            oof_ps.append(pte)
            save_summary(summary)
            print(f"  [{bname} | F{sp}/5] Val={bv:.2f}% AUROC={t1:.4f}% AUPRC={t2:.4f}% ({sec:.1f}s)", flush=True)
        if records:
            finalize_model_block(
                bname, records, oof_ps, n_par,
                {"backbone_params": n_core, "repo_sha": repo_shas["t-PatchGNN"], "protocol": "npatch=6(8h),bs=32,ep=20,Adam1e-3"},
                summary, oof_dict, "t-PatchGNN",
            )
    except Exception as e:
        summary["errors"][bname] = traceback.format_exc()
        save_summary(summary)
        print(f"[ERROR] {bname}: {e}", flush=True)

    # ------------------------------------------------------------------
    # Block 2: Official Warpformer (imJiawen/Warpformer)
    # ------------------------------------------------------------------
    wf_base_sec = 9999.0
    for wf_name, use_stat in [
        ("Warpformer-Official", False),
        ("Warpformer-Official+Static", True),
    ]:
        if use_stat and wf_base_sec > 300.0:
            print(f"\n[*] Skipping {wf_name} because base Warpformer took {wf_base_sec:.1f}s/fold.", flush=True)
            continue
        if elapsed_min() > MAX_TOTAL_MIN:
            print(f"[Budget] Skipping {wf_name} ({elapsed_min():.1f}m)", flush=True)
            break
        try:
            print(f"\n=== Block 2: {wf_name} (imJiawen/Warpformer @ {repo_shas['Warpformer']}) ===", flush=True)
            # 1-batch smoke test
            tr1, _, _, di, ds = load_p12_disjoint(1)
            m_smk = build_official_warpformer(ds, dev, use_static=use_stat)
            tau_smk = compute_warpformer_tau(tr1[2][:4], tr1[1][:4])
            tp_smk = np.clip(tr1[2][:4] / 2880.0, 0.0, 1.0).astype(np.float32)
            out_smk = m_smk(
                torch.from_numpy(tr1[0][:4]).to(dev),
                torch.from_numpy(tr1[1][:4]).to(dev),
                torch.from_numpy(tp_smk).to(dev),
                torch.from_numpy(tau_smk).to(dev),
                torch.from_numpy(tr1[3][:4]).to(dev),
            )
            out_smk.sum().backward()
            del m_smk, out_smk
            torch.cuda.empty_cache()

            records, oof_ps, n_par, n_enc, eff_bs = [], [], None, None, 32
            summary["folds_in_progress"][wf_name] = records
            for sp in range(1, 6):
                if elapsed_min() > MAX_TOTAL_MIN:
                    print(f"  [Budget] Stopping {wf_name} before fold {sp} ({elapsed_min():.1f}m)", flush=True)
                    break
                tr, va, te, di, ds = load_p12_disjoint(sp)
                seed_everything(42 + sp)
                bv, t1, t2, br, sec, pte, n_par, n_enc, eff_bs = run_warpformer_fold(
                    tr, va, te, di, ds, dev, use_static=use_stat, epochs=20, bs=32, lr=1e-3
                )
                records.append(
                    {
                        "fold": sp, "seed": 42 + sp, "val_auroc": round(bv, 4),
                        "auroc": round(t1, 4), "auprc": round(t2, 4), "brier": round(br, 5),
                        "sec": round(sec, 1), "eff_bs": eff_bs,
                    }
                )
                oof_ps.append(pte)
                save_summary(summary)
                print(f"  [{wf_name} | F{sp}/5] Val={bv:.2f}% AUROC={t1:.4f}% AUPRC={t2:.4f}% ({sec:.1f}s, bs={eff_bs})", flush=True)
            if records:
                finalize_model_block(
                    wf_name, records, oof_ps, n_par,
                    {"encoder_params": n_enc, "eff_bs": eff_bs, "repo_sha": repo_shas["Warpformer"], "protocol": "warp_num=[0,14,72],bs=32,ep=20,Adam1e-3"},
                    summary, oof_dict, "Warpformer",
                )
                if not use_stat:
                    wf_base_sec = float(np.mean([r["sec"] for r in records]))
        except Exception as e:
            summary["errors"][wf_name] = traceback.format_exc()
            save_summary(summary)
            print(f"[ERROR] {wf_name}: {e}", flush=True)

    # ------------------------------------------------------------------
    # Block 3: Official mims-harvard/Raindrop (Raindrop_v2)
    # ------------------------------------------------------------------
    rd_name = "Raindrop_v2-Official"
    if elapsed_min() < MAX_TOTAL_MIN:
        try:
            print(f"\n=== Block 3: {rd_name} (mims-harvard/Raindrop @ {repo_shas['Raindrop']}) ===", flush=True)
            Raindrop_v2 = prepare_official_raindrop_module()
            # 1-batch smoke test
            tr1, _, _, di, ds = load_p12_disjoint(1)
            m_smk = build_official_raindrop(Raindrop_v2, dev)
            len_smk = np.maximum((tr1[1][:4].sum(axis=-1) > 0).sum(axis=1), 1).astype(np.int64)
            src_smk = np.concatenate([tr1[0][:4], tr1[1][:4]], axis=-1).astype(np.float32)
            out_smk, _, _ = m_smk(
                torch.from_numpy(src_smk).permute(1, 0, 2).to(dev),
                torch.from_numpy(tr1[3][:4]).to(dev),
                torch.from_numpy((tr1[2][:4] / 60.0).astype(np.float32)).permute(1, 0).to(dev),
                torch.from_numpy(len_smk).to(dev),
            )
            out_smk.sum().backward()
            del m_smk, out_smk
            torch.cuda.empty_cache()

            records, oof_ps, n_par = [], [], None
            summary["folds_in_progress"][rd_name] = records
            for sp in range(1, 6):
                if elapsed_min() > MAX_TOTAL_MIN:
                    print(f"  [Budget] Stopping {rd_name} before fold {sp} ({elapsed_min():.1f}m)", flush=True)
                    break
                tr, va, te, di, ds = load_p12_disjoint(sp)
                seed_everything(42 + sp)
                bv, t1, t2, br, sec, pte, n_par = run_raindrop_fold(
                    Raindrop_v2, tr, va, te, dev, epochs=20, bs=128, lr=1e-4
                )
                records.append(
                    {
                        "fold": sp, "seed": 42 + sp, "val_auroc": round(bv, 4),
                        "auroc": round(t1, 4), "auprc": round(t2, 4), "brier": round(br, 5), "sec": round(sec, 1),
                    }
                )
                oof_ps.append(pte)
                save_summary(summary)
                print(f"  [{rd_name} | F{sp}/5] Val={bv:.2f}% AUROC={t1:.4f}% AUPRC={t2:.4f}% ({sec:.1f}s)", flush=True)
            if records:
                finalize_model_block(
                    rd_name, records, oof_ps, n_par,
                    {"repo_sha": repo_shas["Raindrop"], "protocol": "d_ob=4,bs=128,ep=20,Adam1e-4,ReduceLROnPlateau"},
                    summary, oof_dict, "Raindrop",
                )
        except Exception as e:
            summary["errors"][rd_name] = traceback.format_exc()
            save_summary(summary)
            print(f"[ERROR] {rd_name}: {e}", flush=True)

    print(f"\n[*] All Official Baseline blocks finished in {elapsed_min():.2f}m | Results saved to {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
