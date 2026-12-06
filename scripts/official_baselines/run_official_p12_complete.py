# -*- coding: utf-8 -*-
"""Wave 1: Golden-Standard Official External Baselines on Record-Disjoint P12 (5-Fold CV).

Completes all 5/5 folds under strict data, static-feature, and metric parity for:
  1. imJiawen/Warpformer   (Hie_Encoder + aligned 9-D static head)
  2. mims-harvard/Raindrop (Raindrop_v2, d_static=9, static=True)
  3. reml-lab/mTAN         (enc_mtan_classif + aligned 9-D static head)

Together with our already-complete 5/5 runs for:
  - BorgwardtLab/Set_Functions_for_Time_Series (SeFT, 84.44 / 48.39)
  - qianlima-lab/Hi-Patch (Hi_Patch, 85.15 / 50.64)
this yields a complete, fair 5-baseline x 5-fold official-repository benchmark on
Record-Disjoint PhysioNet 2012 (N_oof = 11,988).

Runs on dual T4 GPUs in parallel with incremental per-fold JSON checkpointing.
"""

import json
import math
import multiprocessing as mp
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
from scipy.stats import t as t_dist
from scipy.stats import ttest_rel
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

T_START = time.time()
OUT_DIR = os.environ.get("IMTS_OUT_DIR") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "./results/official_baselines")
WORK_DIR = os.environ.get("IMTS_WORK_DIR") or ("/tmp" if os.path.isdir("/kaggle/working") else os.path.join(OUT_DIR, ".cache"))
SUMMARY_PATH = os.path.join(OUT_DIR, "official_p12_complete_results.json")
OOF_PATH = os.path.join(OUT_DIR, "official_p12_complete_oof.npz")
REPO_ROOT = os.environ.get("IMTS_REPO_ROOT") or os.path.join(WORK_DIR, "official_repos")
DATA_ROOT = os.environ.get("IMTS_DATA_ROOT") or os.path.join(WORK_DIR, "imts_data")
SEEDS = [43, 44, 45, 46, 47]

OURS9D_REF = {
    "raw1": [85.2508, 86.3180, 85.6586, 86.1245, 85.6082],
    "raw2": [51.8854, 56.0818, 50.5195, 56.2935, 55.5818],
    "sec_per_fold": 39.3,
    "params": 106369,
}


def elapsed_min():
    return (time.time() - T_START) / 60.0


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    obj["elapsed_min"] = round(elapsed_min(), 2)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def compute_metrics(y_true, probs):
    auroc = roc_auc_score(y_true, probs) * 100.0
    auprc = average_precision_score(y_true, probs) * 100.0
    brier = brier_score_loss(y_true, np.clip(probs, 0.0, 1.0))
    return float(auroc), float(auprc), float(brier)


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
# Environment Setup & Official Repository Cloning
# ---------------------------------------------------------------------------


def ensure_packages():
    installed = {}
    for pkg, imp in [("torch_geometric", "torch_geometric")]:
        try:
            mod = __import__(imp)
            installed[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            print(f"[*] Installing missing package: {pkg} ...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
            mod = __import__(imp)
            installed[pkg] = getattr(mod, "__version__", "unknown")
    return installed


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

        def _unused(*args, **kwargs):
            raise NotImplementedError("Not needed by Raindrop")

        m_sc.scatter = _scatter_compat
        m_sc.gather_csr = _unused
        m_sc.segment_csr = _unused
        sys.modules["torch_scatter"] = m_sc
        return "pyg_shim"


def inject_torch_sparse_shim():
    try:
        import torch_sparse  # noqa: F401
        return "native"
    except ImportError:
        m_sp = types.ModuleType("torch_sparse")

        class _DummySparseTensor:
            pass

        m_sp.SparseTensor = _DummySparseTensor
        sys.modules["torch_sparse"] = m_sp
        return "shim"


def clone_repo(url, dest_dir):
    if not os.path.exists(dest_dir):
        os.makedirs(os.path.dirname(dest_dir), exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", url, dest_dir], check=True)
    return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=dest_dir).decode().strip()


def setup_official_repos():
    os.makedirs(REPO_ROOT, exist_ok=True)
    return {
        "Raindrop": clone_repo("https://github.com/mims-harvard/Raindrop.git", os.path.join(REPO_ROOT, "Raindrop")),
        "Warpformer": clone_repo("https://github.com/imJiawen/Warpformer.git", os.path.join(REPO_ROOT, "Warpformer")),
        "mTAN": clone_repo("https://github.com/reml-lab/mTAN.git", os.path.join(REPO_ROOT, "mTAN")),
    }


# ---------------------------------------------------------------------------
# Record-Disjoint P12 Data Pipeline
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
# Check 0: Ours-9D Fold-1 Parity Verification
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
    return {
        "params": count_params(mdl),
        "auroc": round(float(t1), 4),
        "ref_auroc": 85.2508,
        "diff_auroc": round(float(t1 - 85.2508), 4),
        "auprc": round(float(t2), 4),
        "ref_auprc": 51.8854,
        "diff_auprc": round(float(t2 - 51.8854), 4),
        "sec": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# Model 1: Official reml-lab/mTAN + Aligned Static Head
# ---------------------------------------------------------------------------


def build_official_mtan(d_inp, d_stat, device):
    mtan_src = os.path.join(REPO_ROOT, "mTAN", "src")
    if mtan_src not in sys.path:
        sys.path.insert(0, mtan_src)
    from models import enc_mtan_classif

    query = torch.linspace(0.0, 1.0, 128)
    core = enc_mtan_classif(
        input_dim=d_inp,
        query=query,
        nhidden=128,
        embed_time=128,
        num_heads=1,
        learn_emb=True,
        device=device,
    ).to(device)
    core.classifier = nn.Identity()

    class MTANOfficialWithStatic(nn.Module):
        def __init__(self, encoder, d_s, nhid=128, dropout=0.2):
            super().__init__()
            self.encoder = encoder
            self.has_stat = d_s > 0
            self.stat_proj = (
                nn.Sequential(nn.Linear(d_s, 32), nn.GELU(), nn.Dropout(dropout)) if self.has_stat else None
            )
            in_d = nhid + (32 if self.has_stat else 0)
            self.classifier = nn.Sequential(
                nn.Linear(in_d, 300),
                nn.ReLU(),
                nn.Linear(300, 300),
                nn.ReLU(),
                nn.Linear(300, 2),
            )

        def forward(self, xb, mb, tb, sb):
            x_cat = torch.cat([xb.float(), mb.float()], dim=-1)
            t_norm = torch.clamp(tb.float() / 2880.0, 0.0, 1.0)
            z = self.encoder(x_cat, t_norm)
            if z.ndim == 1:
                z = z.unsqueeze(0)
            if self.has_stat:
                z = torch.cat([z, self.stat_proj(sb.float())], dim=-1)
            return self.classifier(z)

    return MTANOfficialWithStatic(core, d_stat).to(device)


def run_mtan_fold(fold_idx, tr, va, te, di, ds, device, epochs=20, bs=64, lr=1e-3, log_prefix="[GPU0]"):
    seed = SEEDS[fold_idx - 1]
    seed_everything(seed)
    tr_ds = TensorDataset(*[torch.from_numpy(a) for a in tr])
    va_ds = TensorDataset(*[torch.from_numpy(a) for a in va])
    te_ds = TensorDataset(*[torch.from_numpy(a) for a in te])

    def _run(eff_bs):
        accum = max(1, bs // eff_bs)
        mdl = build_official_mtan(di, ds, device)
        n_params = count_params(mdl)
        tr_ld = DataLoader(tr_ds, batch_size=eff_bs, shuffle=True)
        va_ld = DataLoader(va_ds, batch_size=max(eff_bs * 2, 64), shuffle=False)
        te_ld = DataLoader(te_ds, batch_size=max(eff_bs * 2, 64), shuffle=False)
        opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        ytr = tr[4]
        pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
        crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], device=device))

        def _eval(ld):
            mdl.eval()
            ps, ys = [], []
            with torch.no_grad():
                for xb, mb, tb, sb, yb in ld:
                    logits = mdl(xb.to(device), mb.to(device), tb.to(device), sb.to(device))
                    ps.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
                    ys.append(yb.numpy())
            return np.concatenate(ps), np.concatenate(ys)

        best_v, best_st = -1.0, None
        t0 = time.time()
        for ep in range(1, epochs + 1):
            mdl.train()
            opt.zero_grad(set_to_none=True)
            for bi, (xb, mb, tb, sb, yb) in enumerate(tr_ld):
                logits = mdl(xb.to(device), mb.to(device), tb.to(device), sb.to(device))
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
            if ep in (1, 10, 20):
                print(f"{log_prefix} [mTAND-Official+Static F{fold_idx} ep {ep:2d}/20] Val={v1:.2f}%", flush=True)
        mdl.load_state_dict(best_st)
        pte, yte = _eval(te_ld)
        t1, t2, br = compute_metrics(yte, pte)
        return {
            "fold": fold_idx, "seed": seed, "val_auroc": round(best_v, 4),
            "auroc": round(t1, 4), "auprc": round(t2, 4), "brier": round(br, 5),
            "sec": round(time.time() - t0, 1), "eff_bs": eff_bs, "params": n_params,
        }, pte

    try:
        return _run(bs)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return _run(32)


# ---------------------------------------------------------------------------
# Model 2: Official imJiawen/Warpformer + Aligned Static Head
# ---------------------------------------------------------------------------


def compute_warpformer_tau(tp_np, mask_np):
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


def run_warpformer_fold(fold_idx, tr, va, te, di, ds, device, epochs=20, bs=32, lr=1e-3, log_prefix="[GPU]"):
    seed = SEEDS[fold_idx - 1]
    seed_everything(seed)
    wf_root = os.path.join(REPO_ROOT, "Warpformer")
    if wf_root not in sys.path:
        sys.path.insert(0, wf_root)
    from warpformer.Models import Hie_Encoder

    def _prep_ds(split_tuple):
        X, M, T, S, y = split_tuple
        tp_norm = np.clip(T / 2880.0, 0.0, 1.0).astype(np.float32)
        tau = compute_warpformer_tau(T, M)
        return TensorDataset(
            torch.from_numpy(X), torch.from_numpy(M),
            torch.from_numpy(tp_norm), torch.from_numpy(tau),
            torch.from_numpy(S), torch.from_numpy(y),
        )

    tr_ds, va_ds, te_ds = _prep_ds(tr), _prep_ds(va), _prep_ds(te)

    def _build():
        opt = SimpleNamespace(
            device=device, task="physio", num_types=di, n_classes=2,
            d_model=64, d_inner_hid=64, d_k=8, d_v=8, n_head=1, n_layers=3,
            dropout=0.0, warp_num=[0, 14, 72], hourly=False, nonneg_trans="sigmoid",
            input_only=False, dec_only=False, remove_rep=None, warpfunc="l2",
            warpact="relu", only_down=False, full_attn=False,
        )
        enc = Hie_Encoder(opt=opt, num_types=di, d_model=64, d_inner=64, n_layers=3, n_head=1, d_k=8, d_v=8, dropout=0.0).to(device)

        class WarpformerAlignedWithStatic(nn.Module):
            def __init__(self, encoder, d_s):
                super().__init__()
                self.encoder = encoder
                self.stat_proj = nn.Sequential(nn.Linear(d_s, 32), nn.GELU(), nn.Dropout(0.2))
                self.cls = nn.Linear(64 + 32, 2)

            def forward(self, xb, mb, tp_norm, taub, sb):
                valid_steps = mb.sum(dim=(0, 2)) > 0
                lmax = int(torch.where(valid_steps)[0].max().item()) + 1 if valid_steps.any() else 1
                z0 = self.encoder(tp_norm[:, :lmax], xb[:, :lmax], mb[:, :lmax], tau=taub[:, :lmax])
                return self.cls(torch.cat([z0, self.stat_proj(sb.float())], dim=-1))

        return WarpformerAlignedWithStatic(enc, ds).to(device)

    def _run(eff_bs):
        accum = max(1, bs // eff_bs)
        mdl = _build()
        n_params = count_params(mdl)
        n_enc = count_params(mdl.encoder)
        tr_ld = DataLoader(tr_ds, batch_size=eff_bs, shuffle=True)
        va_ld = DataLoader(va_ds, batch_size=max(eff_bs * 2, 32), shuffle=False)
        te_ld = DataLoader(te_ds, batch_size=max(eff_bs * 2, 32), shuffle=False)
        opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        ytr = tr[4]
        pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
        crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], device=device))

        def _eval(ld):
            mdl.eval()
            ps, ys = [], []
            with torch.no_grad():
                for xb, mb, tpb, taub, sb, yb in ld:
                    logits = mdl(xb.to(device), mb.to(device), tpb.to(device), taub.to(device), sb.to(device))
                    ps.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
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
            if ep in (1, 10, 20):
                print(f"{log_prefix} [Warpformer-Official+Static F{fold_idx} ep {ep:2d}/20] Val={v1:.2f}%", flush=True)
        mdl.load_state_dict(best_st)
        pte, yte = _eval(te_ld)
        t1, t2, br = compute_metrics(yte, pte)
        return {
            "fold": fold_idx, "seed": seed, "val_auroc": round(best_v, 4),
            "auroc": round(t1, 4), "auprc": round(t2, 4), "brier": round(br, 5),
            "sec": round(time.time() - t0, 1), "eff_bs": eff_bs, "params": n_params, "encoder_params": n_enc,
        }, pte

    try:
        return _run(bs)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return _run(16)


# ---------------------------------------------------------------------------
# Model 3: Official mims-harvard/Raindrop (Raindrop_v2, Aligned)
# ---------------------------------------------------------------------------


def prepare_official_raindrop_module():
    rd_code_dir = os.path.join(REPO_ROOT, "Raindrop", "code")
    if rd_code_dir not in sys.path:
        sys.path.insert(0, rd_code_dir)
    inject_torch_sparse_shim()
    inject_torch_scatter_shim()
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


def run_raindrop_fold(fold_idx, tr, va, te, di, ds, device, epochs=20, bs=128, lr=1e-3, log_prefix="[GPU1]"):
    seed = SEEDS[fold_idx - 1]
    seed_everything(seed)
    Raindrop_v2 = prepare_official_raindrop_module()
    global_structure = torch.ones(di, di, device=device)
    mdl = Raindrop_v2(
        d_inp=di, d_model=di * 4, nhead=2, nhid=2 * di * 4, nlayers=2, dropout=0.2,
        max_len=tr[0].shape[1], d_static=ds, MAX=100, perc=0.5, aggreg="mean", n_classes=2,
        global_structure=global_structure, sensor_wise_mask=False, static=True,
    ).to(device)
    n_params = count_params(mdl)

    def _to_rd_ds(split_tuple):
        X, M, T, S, y = split_tuple
        lengths = np.maximum((M.sum(axis=-1) > 0).sum(axis=1), 1).astype(np.int64)
        src = np.concatenate([X, M], axis=-1).astype(np.float32)
        t_hr = (T / 60.0).astype(np.float32)
        return TensorDataset(
            torch.from_numpy(src), torch.from_numpy(S.astype(np.float32)),
            torch.from_numpy(t_hr), torch.from_numpy(lengths), torch.from_numpy(y.astype(np.int64)),
        )

    tr_ld = DataLoader(_to_rd_ds(tr), batch_size=bs, shuffle=True)
    va_ld = DataLoader(_to_rd_ds(va), batch_size=bs, shuffle=False)
    te_ld = DataLoader(_to_rd_ds(te), batch_size=bs, shuffle=False)

    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    ytr = tr[4]
    pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], device=device))

    def _eval(ld):
        mdl.eval()
        ps, ys = [], []
        with torch.no_grad():
            for srcb, sb, tb, lenb, yb in ld:
                out, _, _ = mdl(srcb.permute(1, 0, 2).to(device), sb.to(device), tb.permute(1, 0).to(device), lenb.to(device))
                ps.append(torch.softmax(out.float(), dim=-1)[:, 1].cpu().numpy())
                ys.append(yb.numpy())
        return np.concatenate(ps), np.concatenate(ys)

    best_v, best_st = -1.0, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        mdl.train()
        for srcb, sb, tb, lenb, yb in tr_ld:
            opt.zero_grad(set_to_none=True)
            out, _, _ = mdl(srcb.permute(1, 0, 2).to(device), sb.to(device), tb.permute(1, 0).to(device), lenb.to(device))
            loss = crit(out, yb.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
        sched.step()
        pv, yv = _eval(va_ld)
        v1 = roc_auc_score(yv, pv) * 100.0
        if v1 > best_v:
            best_v = v1
            best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        if ep in (1, 10, 20):
            print(f"{log_prefix} [Raindrop_v2-Aligned F{fold_idx} ep {ep:2d}/20] Val={v1:.2f}%", flush=True)
    mdl.load_state_dict(best_st)
    pte, yte = _eval(te_ld)
    t1, t2, br = compute_metrics(yte, pte)
    return {
        "fold": fold_idx, "seed": seed, "val_auroc": round(best_v, 4),
        "auroc": round(t1, 4), "auprc": round(t2, 4), "brier": round(br, 5),
        "sec": round(time.time() - t0, 1), "eff_bs": bs, "params": n_params,
    }, pte


# ---------------------------------------------------------------------------
# Dual-GPU Workers & Main
# ---------------------------------------------------------------------------


def gpu0_worker(out_json, oof_npz):
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        dev = torch.device("cuda:0")
    else:
        dev = torch.device("cpu")
    res = {"gpu": 0, "folds": {"mTAND-Official+Static": [], "Warpformer-Official+Static": []}, "errors": {}}
    oofs = {}

    for f_idx in range(1, 6):
        try:
            tr, va, te, di, ds = load_p12_disjoint(f_idx)
            rec, probs = run_mtan_fold(f_idx, tr, va, te, di, ds, dev, log_prefix="[GPU0]")
            res["folds"]["mTAND-Official+Static"].append(rec)
            oofs[f"mTAND_f{f_idx}"] = probs
            print(f"[GPU0] [mTAND-Official+Static | F{f_idx}/5] AUROC={rec['auroc']:.2f}% AUPRC={rec['auprc']:.2f}% ({rec['sec']:.1f}s)", flush=True)
        except Exception:
            res["errors"][f"mTAND_f{f_idx}"] = traceback.format_exc()
            print(f"[GPU0] ERR mTAND F{f_idx}:\n{res['errors'][f'mTAND_f{f_idx}']}", flush=True)
        save_json(out_json, res)

    for f_idx in [1, 2, 3]:
        try:
            tr, va, te, di, ds = load_p12_disjoint(f_idx)
            rec, probs = run_warpformer_fold(f_idx, tr, va, te, di, ds, dev, log_prefix="[GPU0]")
            res["folds"]["Warpformer-Official+Static"].append(rec)
            oofs[f"WarpformerStatic_f{f_idx}"] = probs
            print(f"[GPU0] [Warpformer-Official+Static | F{f_idx}/5] AUROC={rec['auroc']:.2f}% AUPRC={rec['auprc']:.2f}% ({rec['sec']:.1f}s)", flush=True)
        except Exception:
            res["errors"][f"WarpformerStatic_f{f_idx}"] = traceback.format_exc()
            print(f"[GPU0] ERR Warpformer F{f_idx}:\n{res['errors'][f'WarpformerStatic_f{f_idx}']}", flush=True)
        save_json(out_json, res)

    np.savez(oof_npz, **oofs)


def gpu1_worker(out_json, oof_npz, gpu_idx=1):
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_idx)
        dev = torch.device(f"cuda:{gpu_idx}")
    else:
        dev = torch.device("cpu")
    res = {"gpu": gpu_idx, "folds": {"Warpformer-Official+Static": [], "Raindrop_v2-Aligned": []}, "errors": {}}
    oofs = {}

    for f_idx in [4, 5]:
        try:
            tr, va, te, di, ds = load_p12_disjoint(f_idx)
            rec, probs = run_warpformer_fold(f_idx, tr, va, te, di, ds, dev, log_prefix=f"[GPU{gpu_idx}]")
            res["folds"]["Warpformer-Official+Static"].append(rec)
            oofs[f"WarpformerStatic_f{f_idx}"] = probs
            print(f"[GPU{gpu_idx}] [Warpformer-Official+Static | F{f_idx}/5] AUROC={rec['auroc']:.2f}% AUPRC={rec['auprc']:.2f}% ({rec['sec']:.1f}s)", flush=True)
        except Exception:
            res["errors"][f"WarpformerStatic_f{f_idx}"] = traceback.format_exc()
            print(f"[GPU{gpu_idx}] ERR Warpformer F{f_idx}:\n{res['errors'][f'WarpformerStatic_f{f_idx}']}", flush=True)
        save_json(out_json, res)

    for f_idx in range(1, 6):
        try:
            tr, va, te, di, ds = load_p12_disjoint(f_idx)
            rec, probs = run_raindrop_fold(f_idx, tr, va, te, di, ds, dev, lr=1e-3, log_prefix=f"[GPU{gpu_idx}]")
            res["folds"]["Raindrop_v2-Aligned"].append(rec)
            oofs[f"RaindropAligned_f{f_idx}"] = probs
            print(f"[GPU{gpu_idx}] [Raindrop_v2-Aligned | F{f_idx}/5] AUROC={rec['auroc']:.2f}% AUPRC={rec['auprc']:.2f}% ({rec['sec']:.1f}s)", flush=True)
        except Exception:
            res["errors"][f"RaindropAligned_f{f_idx}"] = traceback.format_exc()
            print(f"[GPU{gpu_idx}] ERR Raindrop F{f_idx}:\n{res['errors'][f'RaindropAligned_f{f_idx}']}", flush=True)
        save_json(out_json, res)

    np.savez(oof_npz, **oofs)


def main():
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)]
    print(f"[*] Wave 1 Official P12 Benchmark | GPUs={n_gpus} {gpu_names} | torch={torch.__version__}", flush=True)

    pkgs = ensure_packages()
    repo_shas = setup_official_repos()
    print(f"[*] Packages={pkgs} | Repo SHAs={repo_shas}", flush=True)

    dev0 = torch.device("cuda:0" if n_gpus > 0 else "cpu")
    chk = run_check0_ours9d(dev0)
    print(f"[*] Check 0 Ours-9D F1 Parity: AUROC={chk['auroc']:.4f} (diff={chk['diff_auroc']:+.4f}), AUPRC={chk['auprc']:.4f} (diff={chk['diff_auprc']:+.4f}), {chk['sec']}s", flush=True)

    # 2-second mTAND smoke forward check before launching 2-hour dual-GPU run
    tr1, _, _, di1, ds1 = load_p12_disjoint(1)
    m_smk = build_official_mtan(di1, ds1, dev0)
    with torch.no_grad():
        out_smk = m_smk(
            torch.from_numpy(tr1[0][:4]).to(dev0),
            torch.from_numpy(tr1[1][:4]).to(dev0),
            torch.from_numpy(tr1[2][:4]).to(dev0),
            torch.from_numpy(tr1[3][:4]).to(dev0),
        )
    print(f"[*] mTAND-Official+Static smoke OK: params={count_params(m_smk):,d}, out={tuple(out_smk.shape)}", flush=True)
    del m_smk, out_smk
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out0, out1 = os.path.join(OUT_DIR, "p12_gpu0.json"), os.path.join(OUT_DIR, "p12_gpu1.json")
    oof0, oof1 = os.path.join(OUT_DIR, "p12_oof_gpu0.npz"), os.path.join(OUT_DIR, "p12_oof_gpu1.npz")

    if n_gpus >= 2:
        ctx = mp.get_context("spawn")
        p0 = ctx.Process(target=gpu0_worker, args=(out0, oof0))
        p1 = ctx.Process(target=gpu1_worker, args=(out1, oof1, 1))
        p0.start()
        p1.start()
        p0.join()
        p1.join()
    else:
        gpu0_worker(out0, oof0)
        gpu1_worker(out1, oof1, gpu_idx=0)

    merged_folds = {"mTAND-Official+Static": [], "Warpformer-Official+Static": [], "Raindrop_v2-Aligned": []}
    errors = {}
    for p in (out0, out1):
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            for k, lst in d.get("folds", {}).items():
                merged_folds[k].extend(lst)
            errors.update(d.get("errors", {}))

    models_summary = {}
    for k, lst in merged_folds.items():
        if not lst:
            continue
        lst_sorted = sorted(lst, key=lambda r: r["fold"])
        m1_l = [r["auroc"] for r in lst_sorted]
        m2_l = [r["auprc"] for r in lst_sorted]
        br_l = [r["brier"] for r in lst_sorted]
        t_l = [r["sec"] for r in lst_sorted]
        s = summarize_5fold(m1_l, m2_l, br_l)
        s["params"] = lst_sorted[0]["params"]
        if "encoder_params" in lst_sorted[0]:
            s["encoder_params"] = lst_sorted[0]["encoder_params"]
        s["sec_per_fold"] = round(float(np.mean(t_l)), 1)
        s["folds"] = lst_sorted
        s["vs_ours9d"] = paired_compare("Ours-9D", OURS9D_REF["raw1"], OURS9D_REF["raw2"], m1_l, m2_l)
        models_summary[k] = s

    all_oofs = {}
    for op in (oof0, oof1):
        if os.path.exists(op):
            with np.load(op) as z:
                for k in z.files:
                    all_oofs[k] = z[k]
    if all_oofs:
        np.savez(OOF_PATH, **all_oofs)

    summary = {
        "dataset": "P12-Disjoint-5Fold",
        "n_gpus": n_gpus,
        "gpu_names": gpu_names,
        "torch_version": torch.__version__,
        "packages": pkgs,
        "repo_shas": repo_shas,
        "ours9d_ref": OURS9D_REF,
        "check0_parity_fold1": chk,
        "models": models_summary,
        "errors": errors,
    }
    save_json(SUMMARY_PATH, summary)

    print("\n================ WAVE 1: P12-DISJOINT OFFICIAL SUMMARY ================", flush=True)
    for k, s in models_summary.items():
        v = s["vs_ours9d"]
        p1 = f"{v['pt_auroc']:.4f}" if "pt_auroc" in v else "-"
        p2 = f"{v['pt_auprc']:.4f}" if "pt_auprc" in v else "-"
        print(
            f"{k:28s} | folds={s['n_folds']}/5 | params={s['params']:10,d} | "
            f"AUROC={s['m1']:.2f}±{s['s1']:.2f} (p={p1}) | "
            f"AUPRC={s['m2']:.2f}±{s['s2']:.2f} (p={p2}) | {s['sec_per_fold']:.1f}s/fold",
            flush=True,
        )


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
        SUMMARY_PATH = os.path.join(OUT_DIR, "official_p12_complete_results.json")
        OOF_PATH = os.path.join(OUT_DIR, "official_p12_complete_oof.npz")
    if args.repo_root:
        REPO_ROOT = args.repo_root
        os.environ["IMTS_REPO_ROOT"] = REPO_ROOT
    if args.data_root:
        DATA_ROOT = args.data_root
        os.environ["IMTS_DATA_ROOT"] = DATA_ROOT
    os.makedirs(OUT_DIR, exist_ok=True)
    main()
