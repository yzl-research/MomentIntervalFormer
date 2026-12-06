# -*- coding: utf-8 -*-
"""Wave 2A: Golden-Standard Official External Baselines on Record-Disjoint P19 (5-Fold CV).

Benchmarks 4 native-classification official repositories under strict data, static-feature
(6-D), split, and metric parity on PhysioNet-2019 Sepsis (N = 39,088, T = 60, C = 34, D_s = 6):
  1. BorgwardtLab/Set_Functions_for_Time_Series (SeFT, DeepSetAttentionModel, TF 2.21)
  2. reml-lab/mTAN                              (enc_mtan_classif + aligned 6-D static head)
  3. imJiawen/Warpformer                        (Hie_Encoder + aligned 6-D static head)
  4. mims-harvard/Raindrop                      (Raindrop_v2, d_static = 6, static = True)

Process isolation guarantees zero CUDA/framework conflicts:
  - Phase A (--phase check0): Builds P19 cache, verifies Ours-9D Fold-1 parity, and runs
    1-batch smoke tests for mTAN, Warpformer, and Raindrop_v2 in a clean PyTorch subprocess.
  - Phase B (--phase seft): Runs 5-fold SeFT-Official in an isolated TF 2.21 + tf-keras
    subprocess on GPU 0 before releasing all GPU memory.
  - Phase C (default driver): Launches dual-GPU T4x2 PyTorch spawn workers with explicit
    torch.cuda.set_device(gpu_idx) for mTAND+Static, Warpformer+Static, and Raindrop_v2.
"""

import argparse
import glob
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback
import types
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
from scipy.stats import ttest_rel
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

T_START = time.time()
OUT_DIR = os.environ.get("IMTS_OUT_DIR") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "./results/official_baselines")
WORK_DIR = os.environ.get("IMTS_WORK_DIR") or ("/tmp" if os.path.isdir("/kaggle/working") else os.path.join(OUT_DIR, ".cache"))
SUMMARY_PATH = os.path.join(OUT_DIR, "official_p19_part1_results.json")
OOF_PATH = os.path.join(OUT_DIR, "official_p19_part1_oof.npz")
CHECK0_PATH = os.path.join(WORK_DIR, "p19_check0.json")
SHAS_PATH = os.path.join(WORK_DIR, "p19_repo_shas.json")
SEFT_JSON = os.path.join(OUT_DIR, "p19_seft.json")
SEFT_OOF = os.path.join(OUT_DIR, "p19_oof_seft.npz")
REPO_ROOT = os.environ.get("IMTS_REPO_ROOT") or os.path.join(WORK_DIR, "official_repos")
DATA_ROOT = os.environ.get("IMTS_DATA_ROOT") or os.path.join(WORK_DIR, "imts_data")
P19_CACHE = os.path.join(DATA_ROOT, "p19_cache.npz")
SEEDS = [43, 44, 45, 46, 47]

OURS9D_P19_REF = {
    "raw1": [93.1154, 93.3565, 92.3100, 93.4533, 93.1213],
    "raw2": [59.5663, 59.6180, 55.9515, 64.0679, 58.6871],
    "sec_per_fold": 52.2,
}

OURS14D_P19_REF = {
    "raw1": [93.8648, 93.6423, 92.5813, 93.0100, 94.0110],
    "raw2": [62.4304, 61.3300, 59.1451, 60.5902, 60.6661],
    "sec_per_fold": 51.3,
}


def elapsed_min():
    return (time.time() - T_START) / 60.0


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def compute_metrics(y_true, y_prob):
    p = np.nan_to_num(y_prob.astype(np.float64), nan=0.5, posinf=1.0, neginf=0.0)
    auroc = roc_auc_score(y_true, p) * 100.0
    auprc = average_precision_score(y_true, p) * 100.0
    brier = brier_score_loss(y_true, np.clip(p, 0.0, 1.0))
    return float(auroc), float(auprc), float(brier)


def summarize_5fold(m1_l, m2_l, br_l):
    a1 = np.array(m1_l, dtype=np.float64)
    a2 = np.array(m2_l, dtype=np.float64)
    ab = np.array(br_l, dtype=np.float64)
    n = len(a1)
    m1 = float(a1.mean())
    s1 = float(a1.std(ddof=1)) if n > 1 else 0.0
    m2 = float(a2.mean())
    s2 = float(a2.std(ddof=1)) if n > 1 else 0.0
    mb = float(ab.mean())
    sb = float(ab.std(ddof=1)) if n > 1 else 0.0
    if n > 1:
        tc = float(t_dist.ppf(0.975, df=n - 1))
        c1 = tc * s1 / math.sqrt(n)
        c2 = tc * s2 / math.sqrt(n)
    else:
        c1, c2 = 0.0, 0.0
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


def paired_compare(ref_name, ref1, ref2, m1_l, m2_l):
    n = min(len(ref1), len(m1_l))
    if n < 2:
        return {"vs": ref_name, "n": n}
    r1 = np.array(ref1[:n], dtype=np.float64)
    r2 = np.array(ref2[:n], dtype=np.float64)
    a1 = np.array(m1_l[:n], dtype=np.float64)
    a2 = np.array(m2_l[:n], dtype=np.float64)
    d1, d2 = r1 - a1, r2 - a2
    return {
        "vs": ref_name,
        "n": n,
        "delta_auroc": round(float(d1.mean()), 4),
        "pt_auroc": round(float(ttest_rel(r1, a1).pvalue), 6),
        "d_auroc": round(float(d1.mean() / max(d1.std(ddof=1), 1e-12)), 2),
        "delta_auprc": round(float(d2.mean()), 4),
        "pt_auprc": round(float(ttest_rel(r2, a2).pvalue), 6),
        "d_auprc": round(float(d2.mean() / max(d2.std(ddof=1), 1e-12)), 2),
    }


# ---------------------------------------------------------------------------
# Environment & Repository Setup
# ---------------------------------------------------------------------------


def clone_repo(url, dest_dir):
    if not os.path.exists(dest_dir):
        os.makedirs(os.path.dirname(dest_dir), exist_ok=True)
        for attempt in range(1, 4):
            try:
                subprocess.run(["git", "clone", "--depth", "1", url, dest_dir], check=True)
                break
            except subprocess.CalledProcessError:
                if attempt == 3:
                    raise
                time.sleep(3)
    return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=dest_dir).decode().strip()


def setup_official_repos():
    os.makedirs(REPO_ROOT, exist_ok=True)
    return {
        "SeFT": clone_repo("https://github.com/BorgwardtLab/Set_Functions_for_Time_Series.git", os.path.join(REPO_ROOT, "SeFT")),
        "mTAN": clone_repo("https://github.com/reml-lab/mTAN.git", os.path.join(REPO_ROOT, "mTAN")),
        "Warpformer": clone_repo("https://github.com/imJiawen/Warpformer.git", os.path.join(REPO_ROOT, "Warpformer")),
        "Raindrop": clone_repo("https://github.com/mims-harvard/Raindrop.git", os.path.join(REPO_ROOT, "Raindrop")),
    }


def ensure_pyg_packages():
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


# ---------------------------------------------------------------------------
# Record-Disjoint P19 Data Pipeline
# ---------------------------------------------------------------------------


def resolve_p19_csv():
    candidates = [
        "/kaggle/input/prediction-of-sepsis/Dataset.csv",
        "/kaggle/input/datasets/salikhussaini49/prediction-of-sepsis/Dataset.csv",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    hits = glob.glob("/kaggle/input/**/Dataset.csv", recursive=True)
    if hits:
        return hits[0]
    raise FileNotFoundError("Could not find P19 Dataset.csv under /kaggle/input")


def build_p19_cache():
    if os.path.exists(P19_CACHE):
        d = np.load(P19_CACHE)
        return d["X"], d["M"], d["T"], d["S"], d["y"]
    csv_path = resolve_p19_csv()
    os.makedirs(DATA_ROOT, exist_ok=True)
    df = pd.read_csv(csv_path)
    ts_cols = list(df.columns[2:36])
    st_cols = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
    pids = df["Patient_ID"].to_numpy()
    _, idx_start, counts = np.unique(pids, return_index=True, return_counts=True)
    order = np.argsort(idx_start)
    idx_start, counts = idx_start[order], counts[order]
    vals_all = df[ts_cols].to_numpy(dtype=np.float32)
    t_all = df["Hour"].to_numpy(dtype=np.float32)
    st_all = df[st_cols].to_numpy(dtype=np.float32)
    y_all = df["SepsisLabel"].to_numpy(dtype=np.float32)
    keep = (counts > 1) & (counts < 60)
    N = int(keep.sum())
    X = np.zeros((N, 60, len(ts_cols)), dtype=np.float32)
    M = np.zeros((N, 60, len(ts_cols)), dtype=np.float32)
    T = np.zeros((N, 60), dtype=np.float32)
    S = np.zeros((N, len(st_cols)), dtype=np.float32)
    y = np.zeros(N, dtype=np.int64)
    j = 0
    for s0, ln in zip(idx_start, counts):
        if 1 < ln < 60:
            xw = vals_all[s0 : s0 + ln]
            mw = (~np.isnan(xw)).astype(np.float32)
            X[j, :ln] = np.nan_to_num(xw, 0.0)
            M[j, :ln] = mw
            T[j, :ln] = np.nan_to_num(t_all[s0 : s0 + ln], 0.0)
            S[j] = np.nan_to_num(st_all[s0], 0.0)
            y[j] = 1 if y_all[s0 : s0 + ln].max() > 0 else 0
            j += 1
    np.savez(P19_CACHE, X=X, M=M, T=T, S=S, y=y)
    return X, M, T, S, y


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


def load_p19_disjoint(split_idx_1based):
    X, M, T, S, y = build_p19_cache()
    itr, iva, ite = _disjoint_5fold_indices(y, split_idx_1based)
    return _standardize_splits(
        X[itr], M[itr], T[itr], S[itr], y[itr],
        X[iva], M[iva], T[iva], S[iva], y[iva],
        X[ite], M[ite], T[ite], S[ite], y[ite],
    )


# ---------------------------------------------------------------------------
# PyTorch Model Definitions & Fold Runners
# ---------------------------------------------------------------------------


def build_official_mtan(d_inp, d_stat, t_max, device):
    import torch
    import torch.nn as nn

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
        def __init__(self, encoder, d_s, t_scale, nhid=128, dropout=0.2):
            super().__init__()
            self.encoder = encoder
            self.t_scale = float(max(t_scale, 1.0))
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
            t_norm = torch.clamp(tb.float() / self.t_scale, 0.0, 1.0)
            z = self.encoder(x_cat, t_norm)
            if z.ndim == 1:
                z = z.unsqueeze(0)
            if self.has_stat:
                z = torch.cat([z, self.stat_proj(sb.float())], dim=-1)
            return self.classifier(z)

    return MTANOfficialWithStatic(core, d_stat, t_max).to(device)


def compute_warpformer_tau(tp_np, mask_np, t_max):
    t_norm = np.clip(tp_np / float(max(t_max, 1.0)), 0.0, 1.0).astype(np.float32)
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


def build_official_warpformer(d_inp, d_stat, device):
    import torch
    import torch.nn as nn

    wf_root = os.path.join(REPO_ROOT, "Warpformer")
    if wf_root not in sys.path:
        sys.path.insert(0, wf_root)
    from warpformer.Models import Hie_Encoder

    opt = SimpleNamespace(
        device=device,
        task="physio",
        num_types=d_inp,
        n_classes=2,
        d_model=64,
        d_inner_hid=64,
        d_k=8,
        d_v=8,
        n_head=1,
        n_layers=3,
        dropout=0.0,
        warp_num=[0, 12, 60],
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
        opt=opt, num_types=d_inp, d_model=64, d_inner=64, n_layers=3, n_head=1, d_k=8, d_v=8, dropout=0.0
    ).to(device)

    class WarpformerAlignedWithStatic(nn.Module):
        def __init__(self, encoder, d_s):
            super().__init__()
            self.encoder = encoder
            self.has_stat = d_s > 0
            self.stat_proj = nn.Sequential(nn.Linear(d_s, 32), nn.GELU(), nn.Dropout(0.2)) if self.has_stat else None
            self.cls = nn.Linear(64 + (32 if self.has_stat else 0), 2)

        def forward(self, xb, mb, tp_norm, taub, sb):
            valid_steps = mb.sum(dim=(0, 2)) > 0
            lmax = int(torch.where(valid_steps)[0].max().item()) + 1 if valid_steps.any() else 1
            z0 = self.encoder(tp_norm[:, :lmax], xb[:, :lmax], mb[:, :lmax], tau=taub[:, :lmax])
            if self.has_stat:
                z0 = torch.cat([z0, self.stat_proj(sb.float())], dim=-1)
            return self.cls(z0)

    return WarpformerAlignedWithStatic(enc, d_stat).to(device)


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


def build_official_raindrop(d_inp, d_stat, max_len, device):
    import torch

    Raindrop_v2 = prepare_official_raindrop_module()
    global_structure = torch.ones(d_inp, d_inp, device=device)
    return Raindrop_v2(
        d_inp=d_inp,
        d_model=d_inp * 4,
        nhead=2,
        nhid=2 * d_inp * 4,
        nlayers=2,
        dropout=0.2,
        max_len=max_len,
        d_static=d_stat,
        MAX=100,
        perc=0.5,
        aggreg="mean",
        n_classes=2,
        global_structure=global_structure,
        sensor_wise_mask=False,
        static=True,
    ).to(device)


# ---------------------------------------------------------------------------
# Phase A (--phase check0): P19 Parity & Smoke Tests (Clean PyTorch Subprocess)
# ---------------------------------------------------------------------------


def run_phase_check0():
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    def _seed_pt(seed):
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _cnt(m):
        return int(sum(p.numel() for p in m.parameters() if p.requires_grad))

    pkgs = ensure_pyg_packages()
    repo_shas = setup_official_repos()
    save_json(SHAS_PATH, repo_shas)

    X, M, T, S, y = build_p19_cache()
    t_global_max = float(T.max())
    print(
        f"[*] P19 cache OK: shape={X.shape}, pos={int(y.sum())}/{len(y)} ({100.0 * y.mean():.2f}%), "
        f"T_range=[{float(T.min()):.1f}, {t_global_max:.1f}], torch={torch.__version__}, pkgs={pkgs}",
        flush=True,
    )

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
            self.head = nn.Sequential(nn.Linear(in_head, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, num_classes))

        @staticmethod
        def compute_9d_descriptors(x, m, t, step_valid):
            with torch.amp.autocast("cuda", enabled=False):
                xf, mf, tf = x.float(), m.float(), t.float()
                B, T_l, C = xf.shape
                cnt = mf.sum(dim=1)
                has1, has2 = cnt > 0.5, cnt > 1.5
                denom = cnt.clamp(min=1.0)
                obs_mean = (xf * mf).sum(dim=1) / denom
                obs_std = torch.sqrt((((xf - obs_mean.unsqueeze(1)) * mf) ** 2).sum(dim=1) / denom + 1e-6) * has1.float()
                obs_min = torch.where(has1, torch.where(mf > 0.5, xf, 1e9).min(dim=1).values, 0.0)
                obs_max = torch.where(has1, torch.where(mf > 0.5, xf, -1e9).max(dim=1).values, 0.0)
                idx = torch.arange(T_l, device=xf.device, dtype=torch.long).view(1, T_l, 1).expand(B, T_l, C)
                il = torch.where(mf > 0.5, idx, -1).max(dim=1).values.clamp(min=0)
                ifi = torch.where(mf > 0.5, idx, T_l).min(dim=1).values.clamp(max=T_l - 1)
                t_exp = tf.unsqueeze(-1).expand(B, T_l, C)
                last_v = torch.where(has1, xf.gather(1, il.unsqueeze(1)).squeeze(1), 0.0)
                t_l, t_f = t_exp.gather(1, il.unsqueeze(1)).squeeze(1), t_exp.gather(1, ifi.unsqueeze(1)).squeeze(1)
                t_end = torch.where(sv := step_valid, tf, 0.0).max(dim=1).values.clamp(min=1.0).unsqueeze(1)
                rec = torch.where(has1, (t_end - t_l) / t_end, 1.0).clamp(0.0, 1.0)
                spn = torch.where(has2, (t_l - t_f) / t_end, 0.0).clamp(0.0, 1.0)
                return torch.stack(
                    [cnt / float(T_l), torch.log1p(cnt) / math.log1p(float(T_l)), obs_mean, obs_std, obs_min, obs_max, last_v, rec, spn],
                    dim=-1,
                )

        def forward(self, x, m, t, s):
            sv = m.sum(dim=-1) > 0
            if (~sv.any(dim=-1)).any():
                sv = sv.clone()
                sv[~sv.any(dim=-1), 0] = True
            h = self.norm(self.encoder(self.drop(self.val_proj(torch.cat([x, m], dim=-1)) + self.time_enc(t)), src_key_padding_mask=~sv))
            w = sv.unsqueeze(-1).to(h.dtype)
            ht = (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
            d9 = self.compute_9d_descriptors(x, m, t, sv).to(h.dtype)
            zc = self.chan_norm(self.chan_attn((self.mom_proj(d9) + self.chan_embed) * torch.sigmoid(self.rel_gate(d9))))
            cw = torch.softmax(self.chan_pool(zc).float(), dim=1).to(zc.dtype)
            oc = (m.sum(dim=1) > 0.5).unsqueeze(-1).to(zc.dtype)
            feats = [ht, (zc * cw).sum(dim=1), (zc * oc).sum(dim=1) / oc.sum(dim=1).clamp(min=1.0)]
            if self.has_stat:
                feats.append(self.stat_proj(s))
            return self.head(torch.cat(feats, dim=-1)).squeeze(-1)

    tr, va, te, di, ds = load_p19_disjoint(1)
    _seed_pt(43)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    mdl = MomentIntervalFormer9D(di, ds).to(dev)
    tr_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in tr]), batch_size=256, shuffle=True)
    va_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in va]), batch_size=512, shuffle=False)
    te_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in te]), batch_size=512, shuffle=False)
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-5)
    pos_w = float((tr[4] == 0).sum()) / max(float((tr[4] == 1).sum()), 1.0)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=dev))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    def _ev(ld):
        mdl.eval()
        ps, ys = [], []
        with torch.no_grad():
            for xb, mb, tb, sb, yb in ld:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                    logits = mdl(xb.to(dev), mb.to(dev), tb.to(dev), sb.to(dev))
                ps.append(torch.sigmoid(logits.float()).cpu().numpy())
                ys.append(yb.numpy())
        p, ya = np.concatenate(ps), np.concatenate(ys)
        return roc_auc_score(ya, p) * 100.0, average_precision_score(ya, p) * 100.0

    best_v, best_st, t0 = -1.0, None, time.time()
    for _ in range(20):
        mdl.train()
        for xb, mb, tb, sb, yb in tr_ld:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                loss = crit(mdl(xb.to(dev), mb.to(dev), tb.to(dev), sb.to(dev)), yb.float().to(dev))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()
        v1, _ = _ev(va_ld)
        if v1 > best_v:
            best_v = v1
            best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
    mdl.load_state_dict(best_st)
    t1, t2 = _ev(te_ld)
    p_cnt = _cnt(mdl)
    del mdl, opt, crit, scaler
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 1-batch smoke tests for all 3 PyTorch official baselines
    t_max = max(float(tr[2].max()), 1.0)
    xb0 = torch.from_numpy(tr[0][:4]).to(dev)
    mb0 = torch.from_numpy(tr[1][:4]).to(dev)
    tb0 = torch.from_numpy(tr[2][:4]).to(dev)
    sb0 = torch.from_numpy(tr[3][:4]).to(dev)
    tp0 = torch.from_numpy(np.clip(tr[2][:4] / t_max, 0.0, 1.0).astype(np.float32)).to(dev)
    tau0 = torch.from_numpy(compute_warpformer_tau(tr[2][:4], tr[1][:4], t_max)).to(dev)
    lens0 = torch.from_numpy(np.maximum((tr[1][:4].sum(axis=-1) > 0).sum(axis=1), 1).astype(np.int64)).to(dev)
    src0 = torch.from_numpy(np.concatenate([tr[0][:4], tr[1][:4]], axis=-1).astype(np.float32)).to(dev)

    m_mt = build_official_mtan(di, ds, t_max, dev)
    o_mt = m_mt(xb0, mb0, tb0, sb0)
    mt_params = _cnt(m_mt)
    del m_mt, o_mt

    m_wf = build_official_warpformer(di, ds, dev)
    o_wf = m_wf(xb0, mb0, tp0, tau0, sb0)
    wf_params = _cnt(m_wf)
    del m_wf, o_wf

    m_rd = build_official_raindrop(di, ds, tr[0].shape[1], dev)
    o_rd, _, _ = m_rd(src0.permute(1, 0, 2), sb0, tb0.permute(1, 0), lens0)
    rd_params = _cnt(m_rd)
    del m_rd, o_rd
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    out = {
        "n_gpus": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
        "torch_version": torch.__version__,
        "packages": pkgs,
        "repo_shas": repo_shas,
        "p19_shape": list(X.shape),
        "p19_pos": int(y.sum()),
        "ours9d_params": p_cnt,
        "auroc": round(float(t1), 4),
        "ref_auroc": OURS9D_P19_REF["raw1"][0],
        "diff_auroc": round(float(t1 - OURS9D_P19_REF["raw1"][0]), 4),
        "auprc": round(float(t2), 4),
        "ref_auprc": OURS9D_P19_REF["raw2"][0],
        "diff_auprc": round(float(t2 - OURS9D_P19_REF["raw2"][0]), 4),
        "sec": round(time.time() - t0, 1),
        "smoke_params": {"mTAND": mt_params, "Warpformer": wf_params, "Raindrop_v2": rd_params},
    }
    save_json(CHECK0_PATH, out)
    print(
        f"[*] Check 0 Parity F1 (Ours-9D P19): AUROC={t1:.4f}% (diff={out['diff_auroc']:+.4f}), "
        f"AUPRC={t2:.4f}% (diff={out['diff_auprc']:+.4f}), params={p_cnt:,d}, {out['sec']}s | "
        f"Smoke params: {out['smoke_params']}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Phase B (--phase seft): Isolated TF 2.21 Official SeFT 5-Fold Runner
# ---------------------------------------------------------------------------


def patch_seft_repo(seft_root):
    init_path = os.path.join(seft_root, "seft", "models", "__init__.py")
    with open(init_path, "w", encoding="utf-8") as f:
        f.write(
            '"""Patched package init exporting only DeepSetAttentionModel for TF2."""\n'
            "from .deep_set_attention import DeepSetAttentionModel\n"
            "__all__ = ['DeepSetAttentionModel']\n"
        )
    dsa_path = os.path.join(seft_root, "seft", "models", "deep_set_attention.py")
    with open(dsa_path, "r", encoding="utf-8") as f:
        txt = f.read()
    txt = txt.replace(
        "from tensorflow.python.framework.smart_cond import smart_cond",
        "try:\n    from tensorflow.python.framework.smart_cond import smart_cond\nexcept Exception:\n"
        "    def smart_cond(pred, true_fn, false_fn):\n"
        "        return tf.cond(tf.cast(pred, tf.bool), true_fn, false_fn)",
    )
    txt = txt.replace(
        "        if training is None:\n            training = tf.keras.backend.learning_phase()",
        "        if training is None:\n            training = False",
    )
    txt = txt.replace("    def call(self, inputs):", "    def call(self, inputs, training=False):")
    txt = txt.replace(
        "            encoded = self.phi(collected_values)\n"
        "            attentions = self.attention(collected_values, segment_ids, lengths)\n\n"
        "            weighted_values = []\n"
        "            for attention in attentions:\n"
        "                weighted_values.append(encoded * attention)\n\n"
        "            aggregated_values = self.aggregation(\n"
        "                tf.concat(weighted_values, axis=-1), segment_ids)\n"
        "            return self.rho(aggregated_values)",
        "            encoded = self.phi(collected_values, training=training)\n"
        "            attentions = self.attention(collected_values, segment_ids, lengths, training=training)\n\n"
        "            weighted_values = []\n"
        "            for attention in attentions:\n"
        "                weighted_values.append(encoded * attention)\n\n"
        "            aggregated_values = self.aggregation(\n"
        "                tf.concat(weighted_values, axis=-1), segment_ids)\n"
        "            return self.rho(aggregated_values, training=training)",
    )
    with open(dsa_path, "w", encoding="utf-8") as f:
        f.write(txt)


def convert_split_to_seft_tuples_p19(X, M, T, S, y):
    # P19 Hour is already in hours [0..59]
    N = X.shape[0]
    t_hr = T.astype(np.float32)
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


def make_seft_batch(demo, times_l, vals_l, meas_l, lengths, y, idxs):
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


def run_phase_seft():
    os.environ["TF_USE_LEGACY_KERAS"] = "1"
    os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

    try:
        import tf_keras  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tf-keras"], check=False)

    try:
        import tensorflow as tf
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tensorflow"])
        import tensorflow as tf

    seft_root = os.path.join(REPO_ROOT, "SeFT")
    patch_seft_repo(seft_root)
    if seft_root not in sys.path:
        sys.path.insert(0, seft_root)
    from seft.models.deep_set_attention import DeepSetAttentionModel

    tf_gpus = [g.name for g in tf.config.list_physical_devices("GPU")]
    print(f"[*] Phase B SeFT-Official | TF={tf.__version__} | GPUs={tf_gpus}", flush=True)

    def _build_seft(n_modalities):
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
        mdl._n_modalities = n_modalities
        return mdl

    # 1-batch gradient smoke check
    tr1, _, _, di1, _ = load_p19_disjoint(1)
    tr1_c = convert_split_to_seft_tuples_p19(*tr1)
    xb_s, yb_s = make_seft_batch(*tr1_c, np.arange(4))
    m_smk = _build_seft(di1)
    with tf.GradientTape() as tape:
        pr_s = m_smk([tf.constant(a) for a in xb_s], training=True)
        loss_s = tf.reduce_mean(tf.keras.losses.binary_crossentropy(tf.constant(yb_s[:, None]), pr_s))
    grads = tape.gradient(loss_s, m_smk.trainable_variables)
    assert any(g is not None for g in grads), "No gradients in SeFT smoke test!"
    n_params = int(sum(np.prod(v.shape) for v in m_smk.trainable_variables))
    print(f"  [SeFT Smoke OK] d_inp={di1}, params={n_params:,}", flush=True)

    out_obj = {"tf_version": tf.__version__, "tf_gpus": tf_gpus, "params": n_params, "folds": [], "errors": {}}
    oofs = {}

    for sp in range(1, 6):
        seed = SEEDS[sp - 1]
        np.random.seed(seed)
        tf.keras.utils.set_random_seed(seed)
        tr, va, te, di, _ = load_p19_disjoint(sp)
        tr_c = convert_split_to_seft_tuples_p19(*tr)
        va_c = convert_split_to_seft_tuples_p19(*va)
        te_c = convert_split_to_seft_tuples_p19(*te)

        mdl = _build_seft(di)
        opt = tf.keras.optimizers.Adam(learning_rate=1e-3)
        ytr = tr_c[5]
        pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)

        def _predict_all(split_c, bsz=256):
            n = len(split_c[4])
            ps = []
            for st in range(0, n, bsz):
                idxs = np.arange(st, min(st + bsz, n))
                xb, _ = make_seft_batch(*split_c, idxs)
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
        n_tr, bs = len(tr_c[4]), 256
        t0 = time.time()
        rng = np.random.RandomState(seed)
        for ep in range(1, 21):
            ep_t0 = time.time()
            perm = rng.permutation(n_tr)
            for st in range(0, n_tr, bs):
                idxs = perm[st : st + bs]
                xb, yb = make_seft_batch(*tr_c, idxs)
                sw = np.where(yb > 0.5, pos_w, 1.0).astype(np.float32)
                _train_step(
                    tf.constant(xb[0]), tf.constant(xb[1]), tf.constant(xb[2]),
                    tf.constant(xb[3]), tf.constant(xb[4]), tf.constant(yb), tf.constant(sw),
                )
            pv = _predict_all(va_c)
            v1 = roc_auc_score(va_c[5], pv) * 100.0
            if v1 > best_v:
                best_v = v1
                best_weights = [w.copy() for w in mdl.get_weights()]
            if ep in (1, 10, 20):
                print(f"  [SeFT-Official F{sp} ep {ep:2d}/20] Val={v1:.2f}% ({time.time() - ep_t0:.1f}s)", flush=True)

        mdl.set_weights(best_weights)
        pte = _predict_all(te_c)
        t1, t2, br = compute_metrics(te_c[5], pte)
        rec = {
            "fold": sp,
            "seed": seed,
            "val_auroc": round(best_v, 4),
            "auroc": round(t1, 4),
            "auprc": round(t2, 4),
            "brier": round(br, 5),
            "sec": round(time.time() - t0, 1),
            "eff_bs": bs,
            "params": n_params,
        }
        out_obj["folds"].append(rec)
        oofs[f"SeFT_f{sp}"] = pte
        save_json(SEFT_JSON, out_obj)
        np.savez_compressed(SEFT_OOF, **oofs)
        print(f"  [SeFT-Official | F{sp}/5] AUROC={t1:.4f}% AUPRC={t2:.4f}% ({rec['sec']:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Phase C: PyTorch Dual-GPU Fold Runners (mTAND, Warpformer, Raindrop_v2)
# ---------------------------------------------------------------------------


def _seed_torch(seed):
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_mtan_fold(fold_idx, tr, va, te, di, ds, device, epochs=20, bs=128, lr=1e-3, log_prefix="[GPU0]"):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    seed = SEEDS[fold_idx - 1]
    _seed_torch(seed)
    t_max = max(float(tr[2].max()), 1.0)
    tr_ds = TensorDataset(*[torch.from_numpy(a) for a in tr])
    va_ds = TensorDataset(*[torch.from_numpy(a) for a in va])
    te_ds = TensorDataset(*[torch.from_numpy(a) for a in te])

    def _run(eff_bs):
        accum = max(1, bs // eff_bs)
        mdl = build_official_mtan(di, ds, t_max, device)
        n_params = int(sum(p.numel() for p in mdl.parameters() if p.requires_grad))
        tr_ld = DataLoader(tr_ds, batch_size=eff_bs, shuffle=True)
        va_ld = DataLoader(va_ds, batch_size=max(eff_bs * 2, 128), shuffle=False)
        te_ld = DataLoader(te_ds, batch_size=max(eff_bs * 2, 128), shuffle=False)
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
        return _run(max(bs // 2, 32))


def run_warpformer_fold(fold_idx, tr, va, te, di, ds, device, epochs=20, bs=64, lr=1e-3, log_prefix="[GPU]"):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    seed = SEEDS[fold_idx - 1]
    _seed_torch(seed)
    t_max = max(float(tr[2].max()), 1.0)

    def _prep_ds(split_tuple):
        X, M, T, S, y = split_tuple
        tp_norm = np.clip(T / t_max, 0.0, 1.0).astype(np.float32)
        tau = compute_warpformer_tau(T, M, t_max)
        return TensorDataset(
            torch.from_numpy(X), torch.from_numpy(M),
            torch.from_numpy(tp_norm), torch.from_numpy(tau),
            torch.from_numpy(S), torch.from_numpy(y),
        )

    tr_ds, va_ds, te_ds = _prep_ds(tr), _prep_ds(va), _prep_ds(te)

    def _run(eff_bs):
        accum = max(1, bs // eff_bs)
        mdl = build_official_warpformer(di, ds, device)
        n_params = int(sum(p.numel() for p in mdl.parameters() if p.requires_grad))
        n_enc = int(sum(p.numel() for p in mdl.encoder.parameters() if p.requires_grad))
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
        return _run(max(bs // 2, 16))


def run_raindrop_fold(fold_idx, tr, va, te, di, ds, device, epochs=20, bs=256, lr=1e-3, log_prefix="[GPU1]"):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    seed = SEEDS[fold_idx - 1]
    _seed_torch(seed)

    def _to_rd_ds(split_tuple):
        X, M, T, S, y = split_tuple
        lengths = np.maximum((M.sum(axis=-1) > 0).sum(axis=1), 1).astype(np.int64)
        src = np.concatenate([X, M], axis=-1).astype(np.float32)
        t_hr = T.astype(np.float32)  # P19 Hour is already in hours
        return TensorDataset(
            torch.from_numpy(src), torch.from_numpy(S.astype(np.float32)),
            torch.from_numpy(t_hr), torch.from_numpy(lengths), torch.from_numpy(y.astype(np.int64)),
        )

    tr_ds, va_ds, te_ds = _to_rd_ds(tr), _to_rd_ds(va), _to_rd_ds(te)

    def _run(eff_bs):
        accum = max(1, bs // eff_bs)
        mdl = build_official_raindrop(di, ds, tr[0].shape[1], device)
        n_params = int(sum(p.numel() for p in mdl.parameters() if p.requires_grad))
        tr_ld = DataLoader(tr_ds, batch_size=eff_bs, shuffle=True)
        va_ld = DataLoader(va_ds, batch_size=max(eff_bs, 128), shuffle=False)
        te_ld = DataLoader(te_ds, batch_size=max(eff_bs, 128), shuffle=False)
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
            opt.zero_grad(set_to_none=True)
            for bi, (srcb, sb, tb, lenb, yb) in enumerate(tr_ld):
                out, _, _ = mdl(srcb.permute(1, 0, 2).to(device), sb.to(device), tb.permute(1, 0).to(device), lenb.to(device))
                loss = crit(out, yb.to(device)) / float(accum)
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
                print(f"{log_prefix} [Raindrop_v2-Aligned F{fold_idx} ep {ep:2d}/20] Val={v1:.2f}%", flush=True)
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
        return _run(max(bs // 2, 64))


def gpu0_worker(out_json, oof_npz):
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        dev = torch.device("cuda:0")
    else:
        dev = torch.device("cpu")
    res = {"gpu": 0, "folds": {"mTAND-Official+Static": [], "Warpformer-Official+Static": [], "Raindrop_v2-Aligned": []}, "errors": {}}
    oofs = {}

    for f_idx in range(1, 6):
        try:
            tr, va, te, di, ds = load_p19_disjoint(f_idx)
            rec, probs = run_mtan_fold(f_idx, tr, va, te, di, ds, dev, bs=128, log_prefix="[GPU0]")
            res["folds"]["mTAND-Official+Static"].append(rec)
            oofs[f"mTAND_f{f_idx}"] = probs
            print(f"[GPU0] [mTAND-Official+Static | F{f_idx}/5] AUROC={rec['auroc']:.2f}% AUPRC={rec['auprc']:.2f}% ({rec['sec']:.1f}s)", flush=True)
        except Exception:
            res["errors"][f"mTAND_f{f_idx}"] = traceback.format_exc()
            print(f"[GPU0] ERR mTAND F{f_idx}:\n{res['errors'][f'mTAND_f{f_idx}']}", flush=True)
        save_json(out_json, res)
        if oofs:
            np.savez_compressed(oof_npz, **oofs)

    for f_idx in [1, 2, 3]:
        try:
            tr, va, te, di, ds = load_p19_disjoint(f_idx)
            rec, probs = run_warpformer_fold(f_idx, tr, va, te, di, ds, dev, bs=64, log_prefix="[GPU0]")
            res["folds"]["Warpformer-Official+Static"].append(rec)
            oofs[f"WarpformerStatic_f{f_idx}"] = probs
            print(f"[GPU0] [Warpformer-Official+Static | F{f_idx}/5] AUROC={rec['auroc']:.2f}% AUPRC={rec['auprc']:.2f}% ({rec['sec']:.1f}s)", flush=True)
        except Exception:
            res["errors"][f"WarpformerStatic_f{f_idx}"] = traceback.format_exc()
            print(f"[GPU0] ERR Warpformer F{f_idx}:\n{res['errors'][f'WarpformerStatic_f{f_idx}']}", flush=True)
        save_json(out_json, res)
        if oofs:
            np.savez_compressed(oof_npz, **oofs)

    try:
        tr, va, te, di, ds = load_p19_disjoint(1)
        rec, probs = run_raindrop_fold(1, tr, va, te, di, ds, dev, bs=256, lr=1e-3, log_prefix="[GPU0]")
        res["folds"]["Raindrop_v2-Aligned"].append(rec)
        oofs["RaindropAligned_f1"] = probs
        print(f"[GPU0] [Raindrop_v2-Aligned | F1/5] AUROC={rec['auroc']:.2f}% AUPRC={rec['auprc']:.2f}% ({rec['sec']:.1f}s)", flush=True)
    except Exception:
        res["errors"]["RaindropAligned_f1"] = traceback.format_exc()
        print(f"[GPU0] ERR Raindrop F1:\n{res['errors']['RaindropAligned_f1']}", flush=True)
    save_json(out_json, res)
    if oofs:
        np.savez_compressed(oof_npz, **oofs)


def gpu1_worker(out_json, oof_npz, gpu_idx=1):
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_idx)
        dev = torch.device(f"cuda:{gpu_idx}")
    else:
        dev = torch.device("cpu")
    res = {"gpu": gpu_idx, "folds": {"Warpformer-Official+Static": [], "Raindrop_v2-Aligned": []}, "errors": {}}
    oofs = {}

    for f_idx in [4, 5]:
        try:
            tr, va, te, di, ds = load_p19_disjoint(f_idx)
            rec, probs = run_warpformer_fold(f_idx, tr, va, te, di, ds, dev, bs=64, log_prefix=f"[GPU{gpu_idx}]")
            res["folds"]["Warpformer-Official+Static"].append(rec)
            oofs[f"WarpformerStatic_f{f_idx}"] = probs
            print(f"[GPU{gpu_idx}] [Warpformer-Official+Static | F{f_idx}/5] AUROC={rec['auroc']:.2f}% AUPRC={rec['auprc']:.2f}% ({rec['sec']:.1f}s)", flush=True)
        except Exception:
            res["errors"][f"WarpformerStatic_f{f_idx}"] = traceback.format_exc()
            print(f"[GPU{gpu_idx}] ERR Warpformer F{f_idx}:\n{res['errors'][f'WarpformerStatic_f{f_idx}']}", flush=True)
        save_json(out_json, res)
        if oofs:
            np.savez_compressed(oof_npz, **oofs)

    for f_idx in [2, 3, 4, 5]:
        try:
            tr, va, te, di, ds = load_p19_disjoint(f_idx)
            rec, probs = run_raindrop_fold(f_idx, tr, va, te, di, ds, dev, bs=256, lr=1e-3, log_prefix=f"[GPU{gpu_idx}]")
            res["folds"]["Raindrop_v2-Aligned"].append(rec)
            oofs[f"RaindropAligned_f{f_idx}"] = probs
            print(f"[GPU{gpu_idx}] [Raindrop_v2-Aligned | F{f_idx}/5] AUROC={rec['auroc']:.2f}% AUPRC={rec['auprc']:.2f}% ({rec['sec']:.1f}s)", flush=True)
        except Exception:
            res["errors"][f"RaindropAligned_f{f_idx}"] = traceback.format_exc()
            print(f"[GPU{gpu_idx}] ERR Raindrop F{f_idx}:\n{res['errors'][f'RaindropAligned_f{f_idx}']}", flush=True)
        save_json(out_json, res)
        if oofs:
            np.savez_compressed(oof_npz, **oofs)


def main_driver():
    print("[*] Wave 2A: Official P19 (PhysioNet-2019 Sepsis) Benchmark starting...", flush=True)

    # Phase A: Check 0 + repo clones + smoke checks in isolated PyTorch child
    subprocess.run([sys.executable, __file__, "--phase", "check0"], check=True)
    with open(CHECK0_PATH, "r", encoding="utf-8") as f:
        chk = json.load(f)
    n_gpus = int(chk.get("n_gpus", 0))

    # Phase B: Official SeFT (TF 2.21) in isolated subprocess before PyTorch spawn workers
    seft_err = None
    try:
        subprocess.run([sys.executable, __file__, "--phase", "seft"], check=True)
    except Exception:
        seft_err = traceback.format_exc()
        print(f"[!] SeFT subprocess failed:\n{seft_err}", flush=True)

    # Phase C: Dual-GPU T4x2 PyTorch spawn workers (parent never initializes CUDA)
    out0, out1 = os.path.join(OUT_DIR, "p19_gpu0.json"), os.path.join(OUT_DIR, "p19_gpu1.json")
    oof0, oof1 = os.path.join(OUT_DIR, "p19_oof_gpu0.npz"), os.path.join(OUT_DIR, "p19_oof_gpu1.npz")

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

    merged_folds = {
        "SeFT-Official": [],
        "mTAND-Official+Static": [],
        "Warpformer-Official+Static": [],
        "Raindrop_v2-Aligned": [],
    }
    errors = {}
    if seft_err:
        errors["SeFT-Official"] = seft_err
    tf_meta = {}
    if os.path.exists(SEFT_JSON):
        with open(SEFT_JSON, "r", encoding="utf-8") as f:
            sd = json.load(f)
        merged_folds["SeFT-Official"].extend(sd.get("folds", []))
        errors.update(sd.get("errors", {}))
        tf_meta = {"tf_version": sd.get("tf_version"), "tf_gpus": sd.get("tf_gpus")}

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
        s["vs_ours9d"] = paired_compare("Ours-9D", OURS9D_P19_REF["raw1"], OURS9D_P19_REF["raw2"], m1_l, m2_l)
        s["vs_ours14d"] = paired_compare("Ours-14D", OURS14D_P19_REF["raw1"], OURS14D_P19_REF["raw2"], m1_l, m2_l)
        models_summary[k] = s

    all_oofs = {}
    for op in (SEFT_OOF, oof0, oof1):
        if os.path.exists(op):
            with np.load(op) as z:
                for kf in z.files:
                    all_oofs[kf] = z[kf]
    if all_oofs:
        np.savez_compressed(OOF_PATH, **all_oofs)

    summary = {
        "dataset": "P19-Disjoint-5Fold",
        "elapsed_min": round(elapsed_min(), 2),
        "n_gpus": n_gpus,
        "gpu_names": chk.get("gpu_names", []),
        "torch_version": chk.get("torch_version", ""),
        "tf_meta": tf_meta,
        "packages": chk.get("packages", {}),
        "repo_shas": chk.get("repo_shas", {}),
        "references": {"Ours-9D": OURS9D_P19_REF, "Ours-14D": OURS14D_P19_REF},
        "check0_parity_fold1": chk,
        "models": models_summary,
        "errors": errors,
    }
    save_json(SUMMARY_PATH, summary)

    print(f"\n================ WAVE 2A: P19-DISJOINT OFFICIAL SUMMARY ({elapsed_min():.1f}m) ================", flush=True)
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["driver", "check0", "seft"], default="driver")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--repo_root", type=str, default=None)
    parser.add_argument("--data_root", type=str, default=None)
    args = parser.parse_args()
    if args.out_dir:
        OUT_DIR = args.out_dir
        WORK_DIR = os.environ.get("IMTS_WORK_DIR") or os.path.join(OUT_DIR, ".cache")
        os.environ["IMTS_OUT_DIR"] = OUT_DIR
        os.environ["IMTS_WORK_DIR"] = WORK_DIR
        SUMMARY_PATH = os.path.join(OUT_DIR, "official_p19_part1_results.json")
        OOF_PATH = os.path.join(OUT_DIR, "official_p19_part1_oof.npz")
        CHECK0_PATH = os.path.join(WORK_DIR, "p19_check0.json")
        SHAS_PATH = os.path.join(WORK_DIR, "p19_repo_shas.json")
        SEFT_JSON = os.path.join(OUT_DIR, "p19_seft.json")
        SEFT_OOF = os.path.join(OUT_DIR, "p19_oof_seft.npz")
    if args.repo_root:
        REPO_ROOT = args.repo_root
        os.environ["IMTS_REPO_ROOT"] = REPO_ROOT
    if args.data_root:
        DATA_ROOT = args.data_root
        P19_CACHE = os.path.join(DATA_ROOT, "p19_cache.npz")
        os.environ["IMTS_DATA_ROOT"] = DATA_ROOT
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(WORK_DIR, exist_ok=True)
    if args.phase == "check0":
        run_phase_check0()
    elif args.phase == "seft":
        run_phase_seft()
    else:
        main_driver()
