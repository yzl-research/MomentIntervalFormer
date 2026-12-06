# -*- coding: utf-8 -*-
"""Official GitHub t-PatchGNN Baseline Verification on Kaggle GPU (Record-Disjoint P12 5-Fold CV).

Runs the verbatim official usail-hkust/t-PatchGNN backbone (`tPatchGNN` class) on the exact
same 5-fold record-disjoint PhysioNet 2012 protocol (N=11,988, zero overlap, fold-internal
train-only standardization, seeds 43..47) as MomentIntervalFormer, verifies Check 0 Fold-1
parity for Ours-9D, and evaluates both static-enabled and temporal-only classification heads.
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
import torch
import torch.nn as nn
from scipy.stats import t as t_dist
from scipy.stats import ttest_rel
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

T_START = time.time()
MAX_TOTAL_MIN = 280.0
OUT_DIR = os.environ.get("IMTS_OUT_DIR") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "./results/official_baselines")
WORK_DIR = os.environ.get("IMTS_WORK_DIR") or ("/tmp" if os.path.isdir("/kaggle/working") else os.path.join(OUT_DIR, ".cache"))
SUMMARY_PATH = os.path.join(OUT_DIR, "official_tpatchgnn_results.json")
OOF_PATH = os.path.join(OUT_DIR, "official_tpatchgnn_oof.npz")
REPO_ROOT = os.environ.get("IMTS_REPO_ROOT") or os.path.join(WORK_DIR, "official_repos")
DATA_ROOT = os.environ.get("IMTS_DATA_ROOT") or os.path.join(WORK_DIR, "imts_data")

OURS9D_DISJOINT_REF = {
    "raw1": [85.2508, 86.3180, 85.6586, 86.1245, 85.6082],
    "raw2": [51.8854, 56.0818, 50.5195, 56.2935, 55.5818],
    "sec_per_fold": 39.3,
    "params": 106369,
}

COMPACT_TPATCH_REF = {
    "raw1": [85.6462, 86.6201, 85.7185, 85.4959, 85.6182],
    "raw2": [48.9573, 54.7189, 51.8121, 52.4730, 53.7513],
    "sec_per_fold": 153.2,
    "params": 100418,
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


def ensure_reformer_or_shim():
    """Ensure `from reformer_pytorch import LSHSelfAttention` succeeds for tPatchGNN import."""
    try:
        import reformer_pytorch  # noqa: F401
        return f"installed:{getattr(reformer_pytorch, '__version__', 'unknown')}"
    except ImportError:
        try:
            print("[*] Installing reformer_pytorch ...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "reformer_pytorch"])
            import reformer_pytorch  # noqa: F401
            return f"pip:{getattr(reformer_pytorch, '__version__', 'unknown')}"
        except Exception as e:
            print(f"[WARN] reformer_pytorch unavailable ({e}); injecting unused LSHSelfAttention shim.", flush=True)
            mod = types.ModuleType("reformer_pytorch")

            class _UnusedLSHSelfAttention(nn.Module):
                def __init__(self, *args, **kwargs):
                    super().__init__()
                    raise RuntimeError("LSHSelfAttention should not be instantiated by tPatchGNN")

            mod.LSHSelfAttention = _UnusedLSHSelfAttention
            sys.modules["reformer_pytorch"] = mod
            return "shim:unused_LSHSelfAttention"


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
        "t-PatchGNN": clone_repo("https://github.com/usail-hkust/t-PatchGNN.git", os.path.join(REPO_ROOT, "t-PatchGNN")),
    }


# ---------------------------------------------------------------------------
# Data Pipeline (Exact Parity with public_release & push_official_baselines)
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


# ---------------------------------------------------------------------------
# Official usail-hkust/t-PatchGNN Classification Wrapper
# ---------------------------------------------------------------------------


def build_official_tpatchgnn_cls(d_stat, device, use_static=True):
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
        def __init__(self, core, d_s, hid_dim=64, dropout=0.2, with_static=True):
            super().__init__()
            self.core = core
            self.npatch = core.M
            self.ndim = core.N
            self.has_stat = with_static and (d_s > 0)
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

    return OfficialTPatchGNNClassifier(backbone, d_stat, hid_dim=64, dropout=0.2, with_static=use_static).to(device)


def run_tpatchgnn_fold(tr, va, te, ds, device, use_static=True, epochs=20, bs=32, lr=1e-3):
    mdl = build_official_tpatchgnn_cls(ds, device, use_static=use_static)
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
        return np.concatenate(ps), np.concatenate(ys)

    best_v, best_st = -1.0, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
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
        if ep in (1, 10, 20):
            print(f"    [t-PatchGNN ep {ep:2d}/20] Val={v1:.2f}% ({time.time()-ep_t0:.1f}s)", flush=True)
    mdl.load_state_dict(best_st)
    pte, yte = _eval(te_ld)
    t1, t2, br = compute_metrics(yte, pte)
    return best_v, t1, t2, br, time.time() - t0, pte, n_params_total, n_params_core


def finalize_model_block(name, fold_records, oof_probs_list, n_params, extra_meta, summary, oof_dict):
    m1_l = [r["auroc"] for r in fold_records]
    m2_l = [r["auprc"] for r in fold_records]
    br_l = [r["brier"] for r in fold_records]
    t_l = [r["sec"] for r in fold_records]
    res = summarize_5fold(m1_l, m2_l, br_l)
    res["params"] = n_params
    res["sec_per_fold"] = round(float(np.mean(t_l)), 1)
    res.update(extra_meta)
    res["vs_ours9d"] = paired_compare("Ours-9D", OURS9D_DISJOINT_REF["raw1"], OURS9D_DISJOINT_REF["raw2"], m1_l, m2_l)
    res["vs_compact"] = paired_compare("t-PatchGNN-Compact", COMPACT_TPATCH_REF["raw1"], COMPACT_TPATCH_REF["raw2"], m1_l, m2_l)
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
    print(f"[*] Official t-PatchGNN Benchmark started | Device: {dev} ({gpu_name}) | torch={torch.__version__}", flush=True)

    reformer_status = ensure_reformer_or_shim()
    repo_shas = setup_official_repos()
    print(f"[*] reformer_pytorch: {reformer_status} | Official repo SHAs: {repo_shas}", flush=True)

    summary = {
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "reformer_pytorch": reformer_status,
        "repo_shas": repo_shas,
        "references": {"Ours-9D": OURS9D_DISJOINT_REF, "t-PatchGNN-Compact": COMPACT_TPATCH_REF},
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

    static_sec = 9999.0
    for bname, use_stat in [
        ("t-PatchGNN-Official", True),
        ("t-PatchGNN-Official-NoStatic", False),
    ]:
        if (not use_stat) and static_sec > 180.0:
            print(f"\n[*] Skipping {bname} because static run took {static_sec:.1f}s/fold (>180s).", flush=True)
            continue
        if elapsed_min() > MAX_TOTAL_MIN:
            print(f"[Budget] Skipping {bname} ({elapsed_min():.1f}m)", flush=True)
            break
        try:
            print(f"\n=== {bname} (usail-hkust/t-PatchGNN @ {repo_shas['t-PatchGNN']}, use_static={use_stat}) ===", flush=True)
            tr1, _, _, di, ds = load_p12_disjoint(1)
            m_smk = build_official_tpatchgnn_cls(ds, dev, use_static=use_stat)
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
                bv, t1, t2, br, sec, pte, n_par, n_core = run_tpatchgnn_fold(
                    tr, va, te, ds, dev, use_static=use_stat, epochs=20, bs=32, lr=1e-3
                )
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
                    {
                        "backbone_params": n_core,
                        "use_static": use_stat,
                        "repo_sha": repo_shas["t-PatchGNN"],
                        "protocol": "npatch=6(8h),bs=32,ep=20,Adam1e-3",
                    },
                    summary, oof_dict,
                )
                if use_stat:
                    static_sec = float(np.mean([r["sec"] for r in records]))
        except Exception as e:
            summary["errors"][bname] = traceback.format_exc()
            save_summary(summary)
            print(f"[ERROR] {bname}: {e}", flush=True)

    print(f"\n[*] Official t-PatchGNN Benchmark finished in {elapsed_min():.2f}m | Saved to {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--repo_root", type=str, default=None)
    parser.add_argument("--data_root", type=str, default=None)
    args, _ = parser.parse_known_args()
    if args.out_dir:
        OUT_DIR = args.out_dir
        os.environ["IMTS_OUT_DIR"] = OUT_DIR
        SUMMARY_PATH = os.path.join(OUT_DIR, "official_tpatchgnn_results.json")
        OOF_PATH = os.path.join(OUT_DIR, "official_tpatchgnn_oof.npz")
    if args.repo_root:
        REPO_ROOT = args.repo_root
        os.environ["IMTS_REPO_ROOT"] = REPO_ROOT
    if args.data_root:
        DATA_ROOT = args.data_root
        os.environ["IMTS_DATA_ROOT"] = DATA_ROOT
    os.makedirs(OUT_DIR, exist_ok=True)
    main()
