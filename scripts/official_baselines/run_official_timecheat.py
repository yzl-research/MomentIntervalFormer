# -*- coding: utf-8 -*-
"""Official GitHub Remaining Baselines Verification on Kaggle GPU (Record-Disjoint P12 5-Fold CV).

Runs the verbatim official model classes from:
  1. Alrash/TimeCHEAT                       (AAAI 2025, BackBone)
  2. qianlima-lab/Hi-Patch                  (ICML 2025, Hi_Patch)
  3. BorgwardtLab/Set_Functions_for_Time_Series (ICML 2020, DeepSetAttentionModel via TF2)

Evaluates on the exact same 5-fold record-disjoint PhysioNet 2012 protocol
(N=11,988, zero overlap, fold-internal train-only standardization, seeds 43..47)
as MomentIntervalFormer, verifies Check 0 Fold-1 parity for Ours-9D, saves
incremental JSON after every fold, and computes paired comparisons against
both Ours-9D and our compact re-implementations / adaptations.
"""

import gc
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
import torch
import torch.nn as nn
from scipy.stats import t as t_dist
from scipy.stats import ttest_rel
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

T_START = time.time()
MAX_TOTAL_MIN = 300.0
OUT_DIR = os.environ.get("IMTS_OUT_DIR") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "./results/official_baselines")
WORK_DIR = os.environ.get("IMTS_WORK_DIR") or ("/tmp" if os.path.isdir("/kaggle/working") else os.path.join(OUT_DIR, ".cache"))
SUMMARY_PATH = os.path.join(OUT_DIR, "official_remaining_results.json")
OOF_PT_PATH = os.path.join(OUT_DIR, "official_remaining_pytorch_oof.npz")
OOF_SEFT_PATH = os.path.join(OUT_DIR, "official_remaining_seft_oof.npz")
REPO_ROOT = os.environ.get("IMTS_REPO_ROOT") or os.path.join(WORK_DIR, "official_repos")
DATA_ROOT = os.environ.get("IMTS_DATA_ROOT") or os.path.join(WORK_DIR, "imts_data")

OURS9D_DISJOINT_REF = {
    "raw1": [85.2508, 86.3180, 85.6586, 86.1245, 85.6082],
    "raw2": [51.8854, 56.0818, 50.5195, 56.2935, 55.5818],
    "sec_per_fold": 39.3,
    "params": 106369,
}

COMPACT_REFS = {
    "TimeCHEAT": {
        "raw1": [84.8964, 86.5728, 85.0590, 85.2984, 85.8176],
        "raw2": [47.4951, 54.1347, 52.0558, 49.0964, 52.5886],
        "sec_per_fold": 86.6,
        "params": 104953,
    },
    "TimeCHEAT-Wide": {
        "raw1": [85.9890, 86.6394, 85.8519, 85.5346, 86.1234],
        "raw2": [52.7271, 54.1901, 52.9877, 51.4673, 52.7817],
        "sec_per_fold": 115.5,
        "params": 210393,
    },
    "Hi-Patch": {
        "raw1": [83.4678, 85.1837, 82.5884, 83.0954, 83.4779],
        "raw2": [45.4197, 51.4202, 46.2820, 49.5232, 48.6055],
        "sec_per_fold": 98.9,
        "params": 104378,
    },
    "SeFT": {
        "raw1": [83.5260, 85.2070, 82.5806, 84.4924, 83.4322],
        "raw2": [45.4483, 51.5254, 44.8133, 51.5228, 49.0591],
        "sec_per_fold": 61.8,
        "params": 92289,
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
# Environment & Official Repo Setup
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
    return {
        "Raindrop": clone_repo("https://github.com/mims-harvard/Raindrop.git", os.path.join(REPO_ROOT, "Raindrop")),
        "TimeCHEAT": clone_repo("https://github.com/Alrash/TimeCHEAT.git", os.path.join(REPO_ROOT, "TimeCHEAT")),
        "Hi-Patch": clone_repo("https://github.com/qianlima-lab/Hi-Patch.git", os.path.join(REPO_ROOT, "Hi-Patch")),
        "SeFT": clone_repo(
            "https://github.com/BorgwardtLab/Set_Functions_for_Time_Series.git",
            os.path.join(REPO_ROOT, "SeFT"),
        ),
    }


# ---------------------------------------------------------------------------
# Data Pipeline (Exact Parity with public_release)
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
# Ours-9D Definition (Check 0 Fold-1 Parity Verification)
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
        np.savez_compressed(OOF_PT_PATH, **oof_dict)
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


# ---------------------------------------------------------------------------
# Block 1: Official Alrash/TimeCHEAT (AAAI 2025)
# ---------------------------------------------------------------------------


def build_official_timecheat(device):
    tc_root = os.path.join(REPO_ROOT, "TimeCHEAT")
    if tc_root not in sys.path:
        sys.path.insert(0, tc_root)
    from models.model import BackBone

    mdl = BackBone(
        channels=36,
        attn_head=1,
        latent_dim=128,
        n_layers=2,
        ref_points=96,
        n_patches=8,
        dropout=0.1,
        former_factor=1,
        former_dff=256,
        former_output_attention=False,
        former_layers=3,
        former_heads=8,
        former_activation="gelu",
        downstream="classification",
        config={"obs": 1.0, "n_class": 2},
    ).to(device)
    return mdl


def _timecheat_batch_tensor(xb, mb, tb):
    t_norm = torch.clamp(tb.float() / 2880.0, 0.0, 1.0).unsqueeze(-1)
    return torch.cat([xb.float(), mb.float(), t_norm], dim=-1)


def run_timecheat_fold(tr, va, te, device, epochs=20, bs=64, lr=1e-3):
    tr_ds = TensorDataset(*[torch.from_numpy(a) for a in tr])
    va_ds = TensorDataset(*[torch.from_numpy(a) for a in va])
    te_ds = TensorDataset(*[torch.from_numpy(a) for a in te])

    def _run_with_bs(eff_bs):
        accum = max(1, bs // eff_bs)
        mdl = build_official_timecheat(device)
        n_params = count_params(mdl)
        tr_ld = DataLoader(tr_ds, batch_size=eff_bs, shuffle=True)
        va_ld = DataLoader(va_ds, batch_size=max(eff_bs * 2, 32), shuffle=False)
        te_ld = DataLoader(te_ds, batch_size=max(eff_bs * 2, 32), shuffle=False)

        opt = torch.optim.AdamW(mdl.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", patience=10, factor=0.5, min_lr=1e-5
        )
        ytr = tr[4]
        pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
        crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], device=device))

        def _eval(ld):
            mdl.eval()
            ps, ys = [], []
            with torch.no_grad():
                for xb, mb, tb, sb, yb in ld:
                    inp = _timecheat_batch_tensor(xb.to(device), mb.to(device), tb.to(device))
                    logits = mdl(inp)
                    pr = torch.softmax(logits.float(), dim=-1)[:, 1]
                    ps.append(pr.cpu().numpy())
                    ys.append(yb.numpy())
            return np.concatenate(ps), np.concatenate(ys)

        best_v, best_st = -1.0, None
        t0 = time.time()
        for ep in range(1, epochs + 1):
            ep_t0 = time.time()
            mdl.train()
            ep_loss = 0.0
            n_batches = 0
            opt.zero_grad(set_to_none=True)
            for bi, (xb, mb, tb, sb, yb) in enumerate(tr_ld):
                inp = _timecheat_batch_tensor(xb.to(device), mb.to(device), tb.to(device))
                loss = crit(mdl(inp), yb.long().to(device))
                ep_loss += float(loss.item())
                n_batches += 1
                (loss / float(accum)).backward()
                if (bi + 1) % accum == 0 or (bi + 1) == len(tr_ld):
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            sched.step(ep_loss / max(n_batches, 1))
            pv, yv = _eval(va_ld)
            v1 = roc_auc_score(yv, pv) * 100.0
            if v1 > best_v:
                best_v = v1
                best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            if ep in (1, 10, 20):
                print(f"    [TimeCHEAT ep {ep:2d}/20] Val={v1:.2f}% ({time.time()-ep_t0:.1f}s)", flush=True)
        mdl.load_state_dict(best_st)
        pte, yte = _eval(te_ld)
        t1, t2, br = compute_metrics(yte, pte)
        return best_v, t1, t2, br, time.time() - t0, pte, n_params, eff_bs

    try:
        return _run_with_bs(bs)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("  [WARN] TimeCHEAT CUDA OOM at bs=64; falling back to bs=32 with 2x grad accum", flush=True)
        try:
            return _run_with_bs(32)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("  [WARN] TimeCHEAT CUDA OOM at bs=32; falling back to bs=16 with 4x grad accum", flush=True)
            return _run_with_bs(16)


# ---------------------------------------------------------------------------
# Block 2: Official qianlima-lab/Hi-Patch (ICML 2025)
# ---------------------------------------------------------------------------


def inject_torch_scatter_shim():
    try:
        import torch_scatter  # noqa: F401
        return "native"
    except ImportError:
        from torch_geometric.utils import scatter as pyg_scatter

        m_sc = types.ModuleType("torch_scatter")

        def _scatter_compat(src, index, dim=0, out=None, dim_size=None, reduce="sum"):
            r = "sum" if reduce == "add" else reduce
            return pyg_scatter(src, index, dim=dim, dim_size=dim_size, reduce=r)

        m_sc.scatter = _scatter_compat
        sys.modules["torch_scatter"] = m_sc
        return "pyg_shim"


def build_official_hipatch(device):
    inject_torch_scatter_shim()
    hp_root = os.path.join(REPO_ROOT, "Hi-Patch")
    hp_pkg = os.path.join(hp_root, "Hi-Patch")
    for p in (hp_root, hp_pkg):
        if p not in sys.path:
            sys.path.insert(0, p)
    from model.hipatch import Hi_Patch

    args = SimpleNamespace(
        dataset="P12",
        ndim=36,
        d_static=9,
        n_class=2,
        history=48,
        patch_size=6.0,
        stride=6.0,
        npatch=8,
        patch_layer=4,
        scale_patch_size=6.0 / 48.0,
        hid_dim=64,
        nhead=1,
        nlayer=1,
        alpha=1.0,
        res=1.0,
        task="classification",
        device=device,
    )
    return Hi_Patch(args).to(device)


def pack_hipatch_batch(xb, mb, tb, npatch=8):
    """Exact tensorized equivalent of Hi-Patch lib/utils.py::tensorize_normalize_extract_feature_patch."""
    B, T, N = xb.shape
    t_norm = torch.clamp(tb.float() / 2880.0, 0.0, 1.0)
    sv = mb.sum(dim=-1) > 0  # (B, T)
    t_adj = torch.where((t_norm == 0.0) & sv, torch.full_like(t_norm, 1e-4), t_norm)

    idx_t = torch.arange(T, device=xb.device, dtype=torch.long).view(1, 1, T)
    patch_step_masks = []
    for p in range(npatch):
        st = float(p) / float(npatch)
        ed = float(p + 1) / float(npatch)
        in_bin = sv & (t_adj > st) & (t_adj <= ed)
        patch_step_masks.append(in_bin)
    bm = torch.stack(patch_step_masks, dim=1)  # (B, M, T)
    max_len = max(int(bm.sum(dim=-1).max().item()), 1)

    sort_key = torch.where(bm, idx_t, T + 1)
    gather_idx = sort_key.topk(max_len, dim=-1, largest=False).indices  # (B, M, L)
    valid_l = bm.gather(-1, gather_idx).float()  # (B, M, L)

    g_x = gather_idx.unsqueeze(-1).expand(B, npatch, max_len, N)
    x_exp = xb.float().unsqueeze(1).expand(B, npatch, T, N)
    m_exp = mb.float().unsqueeze(1).expand(B, npatch, T, N)
    t_exp = t_adj.unsqueeze(1).expand(B, npatch, T)

    m_p = m_exp.gather(2, g_x) * valid_l.unsqueeze(-1)
    x_p = x_exp.gather(2, g_x) * m_p
    t_p = (t_exp.gather(2, gather_idx) * valid_l).unsqueeze(-1).expand(B, npatch, max_len, N)
    return x_p.contiguous(), t_p.contiguous(), m_p.contiguous()


def run_hipatch_fold(tr, va, te, device, epochs=20, bs=16, lr=1e-3):
    tr_ds = TensorDataset(*[torch.from_numpy(a) for a in tr])
    va_ds = TensorDataset(*[torch.from_numpy(a) for a in va])
    te_ds = TensorDataset(*[torch.from_numpy(a) for a in te])

    def _run_with_bs(eff_bs):
        accum = max(1, bs // eff_bs)
        mdl = build_official_hipatch(device)
        n_params = count_params(mdl)
        tr_ld = DataLoader(tr_ds, batch_size=eff_bs, shuffle=True)
        va_ld = DataLoader(va_ds, batch_size=max(eff_bs * 2, 16), shuffle=False)
        te_ld = DataLoader(te_ds, batch_size=max(eff_bs * 2, 16), shuffle=False)

        opt = torch.optim.Adam(mdl.parameters(), lr=lr)
        ytr = tr[4]
        pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
        crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], device=device))

        def _eval(ld):
            mdl.eval()
            ps, ys = [], []
            with torch.no_grad():
                for xb, mb, tb, sb, yb in ld:
                    xp, tp, mp = pack_hipatch_batch(xb.to(device), mb.to(device), tb.to(device))
                    logits = mdl.classification(xp, tp, mp, sb.float().to(device))
                    pr = torch.softmax(logits.float(), dim=-1)[:, 1]
                    ps.append(pr.cpu().numpy())
                    ys.append(yb.numpy())
            return np.concatenate(ps), np.concatenate(ys)

        best_v, best_st = -1.0, None
        t0 = time.time()
        for ep in range(1, epochs + 1):
            ep_t0 = time.time()
            mdl.train()
            opt.zero_grad(set_to_none=True)
            for bi, (xb, mb, tb, sb, yb) in enumerate(tr_ld):
                xp, tp, mp = pack_hipatch_batch(xb.to(device), mb.to(device), tb.to(device))
                logits = mdl.classification(xp, tp, mp, sb.float().to(device))
                loss = crit(logits, yb.long().to(device)) / float(accum)
                loss.backward()
                if (bi + 1) % accum == 0 or (bi + 1) == len(tr_ld):
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            pv, yv = _eval(va_ld)
            v1 = roc_auc_score(yv, pv) * 100.0
            if v1 > best_v:
                best_v = v1
                best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            if ep in (1, 10, 20):
                print(f"    [Hi-Patch ep {ep:2d}/20] Val={v1:.2f}% ({time.time()-ep_t0:.1f}s)", flush=True)
        mdl.load_state_dict(best_st)
        pte, yte = _eval(te_ld)
        t1, t2, br = compute_metrics(yte, pte)
        return best_v, t1, t2, br, time.time() - t0, pte, n_params, eff_bs

    try:
        return _run_with_bs(bs)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("  [WARN] Hi-Patch CUDA OOM at bs=16; falling back to bs=8 with 2x grad accum", flush=True)
        return _run_with_bs(8)


# ---------------------------------------------------------------------------
# Block 3: Official BorgwardtLab/Set_Functions_for_Time_Series (SeFT TF2 Worker)
# ---------------------------------------------------------------------------

SEFT_WORKER_CODE = r'''# -*- coding: utf-8 -*-
import json
import math
import os
import subprocess
import sys
import time
import traceback

import numpy as np
from scipy.stats import t as t_dist
from scipy.stats import ttest_rel
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

_OUT_DIR = os.environ.get("IMTS_OUT_DIR") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "./results/official_baselines")
_WORK_DIR = os.environ.get("IMTS_WORK_DIR") or ("/tmp" if os.path.isdir("/kaggle/working") else os.path.join(_OUT_DIR, ".cache"))
SUMMARY_PATH = os.path.join(_OUT_DIR, "official_remaining_results.json")
OOF_SEFT_PATH = os.path.join(_OUT_DIR, "official_remaining_seft_oof.npz")
SEFT_ROOT = os.path.join(os.environ.get("IMTS_REPO_ROOT") or os.path.join(_WORK_DIR, "official_repos"), "SeFT")
CACHE_PATH = os.path.join(os.environ.get("IMTS_DATA_ROOT") or os.path.join(_WORK_DIR, "imts_data"), "p12_all_cache.npz")

OURS9D_REF = {
    "raw1": [85.2508, 86.3180, 85.6586, 86.1245, 85.6082],
    "raw2": [51.8854, 56.0818, 50.5195, 56.2935, 55.5818],
}
SEFT_COMPACT_REF = {
    "raw1": [83.5260, 85.2070, 82.5806, 84.4924, 83.4322],
    "raw2": [45.4483, 51.5254, 44.8133, 51.5228, 49.0591],
}


def patch_seft_for_tf2():
    dsa_path = os.path.join(SEFT_ROOT, "seft", "models", "deep_set_attention.py")
    with open(dsa_path, "r", encoding="utf-8") as f:
        txt = f.read()
    orig = txt
    # Legacy smart_cond compatibility across TF 2.15-2.18+
    txt = txt.replace(
        "from tensorflow.python.framework.smart_cond import smart_cond",
        "try:\n    from tensorflow.python.framework.smart_cond import smart_cond\nexcept Exception:\n    def smart_cond(pred, true_fn, false_fn):\n        return tf.cond(tf.cast(pred, tf.bool), true_fn, false_fn)",
    )
    # Remove deprecated K.learning_phase() when training flag is explicitly forwarded
    txt = txt.replace(
        "        if training is None:\n            training = tf.keras.backend.learning_phase()",
        "        if training is None:\n            training = False",
    )
    txt = txt.replace(
        "    def call(self, inputs):",
        "    def call(self, inputs, training=False):",
    )
    txt = txt.replace(
        "attentions = self.attention(collected_values, segment_ids, lengths)",
        "attentions = self.attention(collected_values, segment_ids, lengths, training=training)",
    )
    if txt != orig:
        with open(dsa_path, "w", encoding="utf-8") as f:
            f.write(txt)


def _standardize_splits(Xtr, Mtr, Ttr, Str, ytr, Xva, Mva, Tva, Sva, yva, Xte, Mte, Tte, Ste, yte):
    obs_cnt = np.maximum(Mtr.sum(axis=(0, 1)), 1.0)
    mf = (Xtr * Mtr).sum(axis=(0, 1)) / obs_cnt
    stdf = np.sqrt((((Xtr - mf) * Mtr) ** 2).sum(axis=(0, 1)) / obs_cnt)
    stdf = np.where(stdf < 1e-6, 1.0, stdf)
    ms, ss = Str.mean(axis=0), Str.std(axis=0)
    ss = np.where(ss < 1e-6, 1.0, ss)

    def norm(Xa, Ma, Sa):
        Xn = np.nan_to_num(np.where(Ma > 0, (Xa - mf) / stdf, 0.0).astype(np.float32), 0.0)
        Sn = np.nan_to_num(((Sa - ms) / ss).astype(np.float32), 0.0)
        return Xn, Ma, Sn

    Xtr, Mtr, Str = norm(Xtr, Mtr, Str)
    Xva, Mva, Sva = norm(Xva, Mva, Sva)
    Xte, Mte, Ste = norm(Xte, Mte, Ste)
    return (Xtr, Mtr, Ttr, Str, ytr), (Xva, Mva, Tva, Sva, yva), (Xte, Mte, Tte, Ste, yte)


def load_p12_disjoint(sp):
    d = np.load(CACHE_PATH)
    X, M, T, S, y = d["X"], d["M"], d["T"], d["S"], d["y"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    trainval_idx, ite = list(skf.split(np.zeros(len(y)), y))[sp - 1]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=42 + sp)
    tr_rel, va_rel = next(sss.split(np.zeros(len(trainval_idx)), y[trainval_idx]))
    itr, iva = trainval_idx[tr_rel], trainval_idx[va_rel]
    return _standardize_splits(
        X[itr], M[itr], T[itr], S[itr], y[itr],
        X[iva], M[iva], T[iva], S[iva], y[iva],
        X[ite], M[ite], T[ite], S[ite], y[ite],
    )


def convert_split_to_seft_tuples(X, M, T, S, y):
    N = X.shape[0]
    t_hr = (T / 60.0).astype(np.float32)
    times_list, vals_list, meas_list = [], [], []
    lengths = np.zeros(N, dtype=np.int32)
    for i in range(N):
        ti, ci = np.nonzero(M[i] > 0.5)
        k = len(ti)
        lengths[i] = k
        times_list.append(t_hr[i, ti])
        vals_list.append(X[i, ti, ci])
        meas_list.append(ci.astype(np.int32))
    return S.astype(np.float32), times_list, vals_list, meas_list, lengths, y.astype(np.float32)


def make_batch(demo, times_l, vals_l, meas_l, lengths, y, idxs):
    bsz = len(idxs)
    l_sub = lengths[idxs]
    lmax = max(int(l_sub.max()), 1)
    t_arr = np.zeros((bsz, lmax, 1), dtype=np.float32)
    v_arr = np.zeros((bsz, lmax, 1), dtype=np.float32)
    m_arr = np.zeros((bsz, lmax), dtype=np.int32)
    for bi, ridx in enumerate(idxs):
        ln = int(lengths[ridx])
        if ln > 0:
            t_arr[bi, :ln, 0] = times_l[ridx]
            v_arr[bi, :ln, 0] = vals_l[ridx]
            m_arr[bi, :ln] = meas_l[ridx]
    return (demo[idxs], t_arr, v_arr, m_arr, l_sub), y[idxs]


def main():
    # Install legacy tf-keras BEFORE importing tensorflow so TF_USE_LEGACY_KERAS=1 takes effect
    try:
        import tf_keras  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tf-keras"], check=False)

    try:
        import tensorflow as tf
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tensorflow"])
        import tensorflow as tf

    patch_seft_for_tf2()
    if SEFT_ROOT not in sys.path:
        sys.path.insert(0, SEFT_ROOT)
    from seft.models.deep_set_attention import DeepSetAttentionModel

    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)
    summary["tf_version"] = tf.__version__
    summary["tf_gpus"] = [g.name for g in tf.config.list_physical_devices("GPU")]
    print(f"[*] TF SeFT Worker started | TF={tf.__version__} | GPUs={summary['tf_gpus']}", flush=True)

    def _build_seft():
        mdl = DeepSetAttentionModel(
            output_activation="sigmoid",
            output_dims=1,
            n_phi_layers=4,
            phi_width=128,
            n_psi_layers=2,
            psi_width=64,
            psi_latent_width=128,
            dot_prod_dim=128,
            n_heads=4,
            attn_dropout=0.1,
            latent_width=128,
            phi_dropout=0.1,
            n_rho_layers=2,
            rho_width=128,
            rho_dropout=0.1,
            max_timescale=1000.0,
            n_positional_dims=16,
        )
        mdl._n_modalities = 36
        return mdl

    # 1-batch smoke test
    tr1, _, _ = load_p12_disjoint(1)
    tr1_c = convert_split_to_seft_tuples(*tr1)
    xb_s, yb_s = make_batch(*tr1_c, np.arange(4))
    m_smk = _build_seft()
    with tf.GradientTape() as tape:
        pr_s = m_smk([tf.constant(a) for a in xb_s], training=True)
        loss_s = tf.reduce_mean(tf.keras.losses.binary_crossentropy(tf.constant(yb_s[:, None]), pr_s))
    grads = tape.gradient(loss_s, m_smk.trainable_variables)
    assert any(g is not None for g in grads), "No gradients in SeFT smoke test!"
    print(f"  [SeFT Smoke OK] params={int(sum(np.prod(v.shape) for v in m_smk.trainable_variables)):,}", flush=True)

    bname = "SeFT-Official"
    records = []
    oof_ps = []
    summary["folds_in_progress"][bname] = records
    n_params = None

    for sp in range(1, 6):
        seed = 42 + sp
        np.random.seed(seed)
        tf.keras.utils.set_random_seed(seed)
        tr, va, te = load_p12_disjoint(sp)
        tr_c = convert_split_to_seft_tuples(*tr)
        va_c = convert_split_to_seft_tuples(*va)
        te_c = convert_split_to_seft_tuples(*te)

        mdl = _build_seft()
        opt = tf.keras.optimizers.Adam(learning_rate=1e-3)
        ytr = tr_c[5]
        pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)

        def _predict_all(split_c, bsz=256):
            n = len(split_c[4])
            ps = []
            for st in range(0, n, bsz):
                idxs = np.arange(st, min(st + bsz, n))
                xb, _ = make_batch(*split_c, idxs)
                pr = mdl([tf.constant(a) for a in xb], training=False).numpy().reshape(-1)
                ps.append(pr)
            return np.concatenate(ps, axis=0)

        @tf.function(reduce_retracing=True)
        def _train_step(demo_b, t_b, v_b, m_b, len_b, y_b, sw_b):
            with tf.GradientTape() as tape:
                pred = mdl([demo_b, t_b, v_b, m_b, len_b], training=True)
                pred_c = tf.clip_by_value(pred, 1e-7, 1.0 - 1e-7)
                bce = tf.keras.losses.binary_crossentropy(y_b[:, None], pred_c)
                loss = tf.reduce_mean(bce * sw_b)
            grads = tape.gradient(loss, mdl.trainable_variables)
            opt.apply_gradients(zip(grads, mdl.trainable_variables))
            return loss

        best_v, best_weights = -1.0, None
        n_tr = len(tr_c[4])
        bs = 128
        t0 = time.time()
        rng = np.random.RandomState(seed)
        for ep in range(1, 21):
            ep_t0 = time.time()
            perm = rng.permutation(n_tr)
            for st in range(0, n_tr, bs):
                idxs = perm[st : st + bs]
                xb, yb = make_batch(*tr_c, idxs)
                sw = np.where(yb > 0.5, pos_w, 1.0).astype(np.float32)
                _train_step(
                    tf.constant(xb[0]), tf.constant(xb[1]), tf.constant(xb[2]),
                    tf.constant(xb[3]), tf.constant(xb[4]), tf.constant(yb), tf.constant(sw),
                )
            if n_params is None:
                n_params = int(sum(np.prod(v.shape) for v in mdl.trainable_variables))
            pv = _predict_all(va_c)
            v1 = roc_auc_score(va_c[5], pv) * 100.0
            if v1 > best_v:
                best_v = v1
                best_weights = [w.copy() for w in mdl.get_weights()]
            if ep in (1, 10, 20):
                print(f"    [SeFT ep {ep:2d}/20] Val={v1:.2f}% ({time.time()-ep_t0:.1f}s)", flush=True)

        mdl.set_weights(best_weights)
        pte = _predict_all(te_c)
        yte = te_c[5]
        t1 = roc_auc_score(yte, pte) * 100.0
        t2 = average_precision_score(yte, pte) * 100.0
        br = brier_score_loss(yte, np.clip(pte, 0.0, 1.0))
        sec = time.time() - t0
        records.append({
            "fold": sp, "seed": seed, "val_auroc": round(best_v, 4),
            "auroc": round(t1, 4), "auprc": round(t2, 4), "brier": round(br, 5), "sec": round(sec, 1),
        })
        oof_ps.append(pte)
        with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"  [{bname} | F{sp}/5] Val={best_v:.2f}% AUROC={t1:.4f}% AUPRC={t2:.4f}% ({sec:.1f}s)", flush=True)

    a1 = np.array([r["auroc"] for r in records], dtype=np.float64)
    a2 = np.array([r["auprc"] for r in records], dtype=np.float64)
    ab = np.array([r["brier"] for r in records], dtype=np.float64)
    tc = float(t_dist.ppf(0.975, df=len(a1) - 1))
    m1, s1 = float(a1.mean()), float(a1.std(ddof=1))
    m2, s2 = float(a2.mean()), float(a2.std(ddof=1))
    c1, c2 = tc * s1 / math.sqrt(len(a1)), tc * s2 / math.sqrt(len(a2))

    def _cmp(name, r1_l, r2_l):
        r1, r2 = np.array(r1_l, dtype=np.float64), np.array(r2_l, dtype=np.float64)
        d1, d2 = r1 - a1, r2 - a2
        return {
            "vs": name,
            "delta_auroc": round(float(d1.mean()), 4),
            "pt_auroc": round(float(ttest_rel(r1, a1).pvalue), 6),
            "d_auroc": round(float(d1.mean() / max(d1.std(ddof=1), 1e-12)), 2),
            "delta_auprc": round(float(d2.mean()), 4),
            "pt_auprc": round(float(ttest_rel(r2, a2).pvalue), 6),
            "d_auprc": round(float(d2.mean() / max(d2.std(ddof=1), 1e-12)), 2),
        }

    summary["models"][bname] = {
        "n_folds": len(records),
        "raw1": [round(float(x), 4) for x in a1],
        "raw2": [round(float(x), 4) for x in a2],
        "raw_brier": [round(float(x), 5) for x in ab],
        "m1": round(m1, 2), "s1": round(s1, 2), "ci1": [round(m1 - c1, 2), round(m1 + c1, 2)],
        "m2": round(m2, 2), "s2": round(s2, 2), "ci2": [round(m2 - c2, 2), round(m2 + c2, 2)],
        "brier_mean": round(float(ab.mean()), 4), "brier_std": round(float(ab.std(ddof=1)), 4),
        "params": n_params,
        "sec_per_fold": round(float(np.mean([r["sec"] for r in records])), 1),
        "repo_sha": summary["repo_shas"]["SeFT"],
        "protocol": "DeepSetAttentionModel,phi=4x128,psi=2x64,4heads,bs=128,ep=20,Adam1e-3",
        "vs_ours9d": _cmp("Ours-9D", OURS9D_REF["raw1"], OURS9D_REF["raw2"]),
        "vs_compact": _cmp("SeFT-Compact", SEFT_COMPACT_REF["raw1"], SEFT_COMPACT_REF["raw2"]),
    }
    np.savez_compressed(OOF_SEFT_PATH, seft_official=np.concatenate(oof_ps, axis=0))
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"--> [{bname}] params={n_params:,} | AUROC={m1:.2f}±{s1:.2f} | AUPRC={m2:.2f}±{s2:.2f}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            s = json.load(f)
        s["errors"]["SeFT-Official"] = traceback.format_exc()
        with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2)
        raise
'''


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[*] Remaining Official Baselines Benchmark started | Device: {dev} ({gpu_name}) | torch={torch.__version__}", flush=True)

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
    # Block 1: Official TimeCHEAT (Alrash/TimeCHEAT)
    # ------------------------------------------------------------------
    b1 = "TimeCHEAT-Official"
    try:
        print(f"\n=== Block 1: {b1} (Alrash/TimeCHEAT @ {repo_shas['TimeCHEAT']}) ===", flush=True)
        tr1, _, _, _, _ = load_p12_disjoint(1)
        m_smk = build_official_timecheat(dev)
        inp_smk = _timecheat_batch_tensor(
            torch.from_numpy(tr1[0][:4]).to(dev),
            torch.from_numpy(tr1[1][:4]).to(dev),
            torch.from_numpy(tr1[2][:4]).to(dev),
        )
        m_smk(inp_smk).sum().backward()
        del m_smk, inp_smk
        torch.cuda.empty_cache()

        records, oof_ps, n_par, eff_bs = [], [], None, 64
        summary["folds_in_progress"][b1] = records
        for sp in range(1, 6):
            if elapsed_min() > MAX_TOTAL_MIN:
                print(f"  [Budget] Stopping {b1} before fold {sp} ({elapsed_min():.1f}m)", flush=True)
                break
            tr, va, te, _, _ = load_p12_disjoint(sp)
            seed_everything(42 + sp)
            bv, t1, t2, br, sec, pte, n_par, eff_bs = run_timecheat_fold(tr, va, te, dev, epochs=20, bs=64, lr=1e-3)
            records.append(
                {
                    "fold": sp, "seed": 42 + sp, "val_auroc": round(bv, 4),
                    "auroc": round(t1, 4), "auprc": round(t2, 4), "brier": round(br, 5),
                    "sec": round(sec, 1), "eff_bs": eff_bs,
                }
            )
            oof_ps.append(pte)
            save_summary(summary)
            print(f"  [{b1} | F{sp}/5] Val={bv:.2f}% AUROC={t1:.4f}% AUPRC={t2:.4f}% ({sec:.1f}s, bs={eff_bs})", flush=True)
        if records:
            finalize_model_block(
                b1, records, oof_ps, n_par,
                {"eff_bs": eff_bs, "repo_sha": repo_shas["TimeCHEAT"], "protocol": "rf=96,pa=8,l=2,ld=128,fl=3,ep=20,bs=64,AdamW1e-3"},
                summary, oof_dict, "TimeCHEAT",
            )
    except Exception as e:
        summary["errors"][b1] = traceback.format_exc()
        save_summary(summary)
        print(f"[ERROR] {b1}: {e}", flush=True)

    # ------------------------------------------------------------------
    # Block 2: Official Hi-Patch (qianlima-lab/Hi-Patch)
    # ------------------------------------------------------------------
    b2 = "Hi-Patch-Official"
    if elapsed_min() < MAX_TOTAL_MIN:
        try:
            print(f"\n=== Block 2: {b2} (qianlima-lab/Hi-Patch @ {repo_shas['Hi-Patch']}) ===", flush=True)
            tr1, _, _, _, _ = load_p12_disjoint(1)
            m_smk = build_official_hipatch(dev)
            xp_s, tp_s, mp_s = pack_hipatch_batch(
                torch.from_numpy(tr1[0][:4]).to(dev),
                torch.from_numpy(tr1[1][:4]).to(dev),
                torch.from_numpy(tr1[2][:4]).to(dev),
            )
            m_smk.classification(xp_s, tp_s, mp_s, torch.from_numpy(tr1[3][:4]).float().to(dev)).sum().backward()
            del m_smk, xp_s, tp_s, mp_s
            torch.cuda.empty_cache()

            records, oof_ps, n_par, eff_bs = [], [], None, 16
            summary["folds_in_progress"][b2] = records
            for sp in range(1, 6):
                if elapsed_min() > MAX_TOTAL_MIN:
                    print(f"  [Budget] Stopping {b2} before fold {sp} ({elapsed_min():.1f}m)", flush=True)
                    break
                tr, va, te, _, _ = load_p12_disjoint(sp)
                seed_everything(42 + sp)
                bv, t1, t2, br, sec, pte, n_par, eff_bs = run_hipatch_fold(tr, va, te, dev, epochs=20, bs=16, lr=1e-3)
                records.append(
                    {
                        "fold": sp, "seed": 42 + sp, "val_auroc": round(bv, 4),
                        "auroc": round(t1, 4), "auprc": round(t2, 4), "brier": round(br, 5),
                        "sec": round(sec, 1), "eff_bs": eff_bs,
                    }
                )
                oof_ps.append(pte)
                save_summary(summary)
                print(f"  [{b2} | F{sp}/5] Val={bv:.2f}% AUROC={t1:.4f}% AUPRC={t2:.4f}% ({sec:.1f}s, bs={eff_bs})", flush=True)
            if records:
                finalize_model_block(
                    b2, records, oof_ps, n_par,
                    {"eff_bs": eff_bs, "repo_sha": repo_shas["Hi-Patch"], "protocol": "ps=6,stride=6,npatch=8,hd=64,ep=20,bs=16,Adam1e-3"},
                    summary, oof_dict, "Hi-Patch",
                )
        except Exception as e:
            summary["errors"][b2] = traceback.format_exc()
            save_summary(summary)
            print(f"[ERROR] {b2}: {e}", flush=True)

    # ------------------------------------------------------------------
    # Block 3: Official SeFT (TF2 isolated subprocess after freeing PyTorch VRAM)
    # ------------------------------------------------------------------
    if elapsed_min() < MAX_TOTAL_MIN:
        print(f"\n=== Block 3: SeFT-Official (BorgwardtLab/Set_Functions_for_Time_Series @ {repo_shas['SeFT']}) ===", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        os.makedirs(WORK_DIR, exist_ok=True)
        worker_path = os.path.join(WORK_DIR, "run_seft_tf_worker.py")
        with open(worker_path, "w", encoding="utf-8") as f:
            f.write(SEFT_WORKER_CODE)
        env = os.environ.copy()
        env["IMTS_OUT_DIR"] = OUT_DIR
        env["IMTS_WORK_DIR"] = WORK_DIR
        env["IMTS_REPO_ROOT"] = REPO_ROOT
        env["IMTS_DATA_ROOT"] = DATA_ROOT
        env["TF_USE_LEGACY_KERAS"] = "1"
        env["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
        env["TF_CPP_MIN_LOG_LEVEL"] = "2"
        proc = subprocess.run([sys.executable, worker_path], env=env, check=False)
        if proc.returncode != 0:
            print(f"[ERROR] SeFT TF worker exited with code {proc.returncode}", flush=True)
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            summary = json.load(f)
        save_summary(summary)

    print(f"\n[*] Remaining Official Baselines finished in {elapsed_min():.2f}m | Saved to {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--repo_root", type=str, default=None)
    parser.add_argument("--data_root", type=str, default=None)
    args, _ = parser.parse_known_args()
    if args.out_dir:
        OUT_DIR = args.out_dir
        WORK_DIR = os.environ.get("IMTS_WORK_DIR") or os.path.join(OUT_DIR, ".cache")
        os.environ["IMTS_OUT_DIR"] = OUT_DIR
        os.environ["IMTS_WORK_DIR"] = WORK_DIR
        SUMMARY_PATH = os.path.join(OUT_DIR, "official_remaining_results.json")
        OOF_PT_PATH = os.path.join(OUT_DIR, "official_remaining_pytorch_oof.npz")
        OOF_SEFT_PATH = os.path.join(OUT_DIR, "official_remaining_seft_oof.npz")
    if args.repo_root:
        REPO_ROOT = args.repo_root
        os.environ["IMTS_REPO_ROOT"] = REPO_ROOT
    if args.data_root:
        DATA_ROOT = args.data_root
        os.environ["IMTS_DATA_ROOT"] = DATA_ROOT
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(WORK_DIR, exist_ok=True)
    main()
