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
import glob
import json
import math
import os
import subprocess
import sys
import time
import traceback
import zipfile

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
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    import pandas as pd
except ImportError:
    pd = None


# ---------------------------------------------------------------------------
# Environment / CLI Defaults
# ---------------------------------------------------------------------------


def default_out_dir():
    env_dir = os.environ.get("IMTS_OUT_DIR")
    if env_dir:
        return env_dir
    return "/kaggle/working" if os.path.isdir("/kaggle/working") else "./results"


def default_data_root():
    env_dir = os.environ.get("IMTS_DATA_ROOT")
    if env_dir:
        return env_dir
    return "/tmp/imts_data" if os.path.isdir("/kaggle/working") else "./data"


# ---------------------------------------------------------------------------
# Model Definition (verbatim from moment_interval_former/model.py)
# ---------------------------------------------------------------------------


class ContinuousTimeEncoding(nn.Module):
    """Sinusoidal continuous-time positional encoding over raw elapsed timestamps."""

    def __init__(self, d_model):
        super().__init__()
        half = d_model // 2
        div = torch.exp(torch.arange(0, half, dtype=torch.float32) * (-math.log(10000.0) / max(half, 1)))
        self.register_buffer("div", div, persistent=False)

    def forward(self, t):
        ang = t.unsqueeze(-1) * self.div.view(*([1] * t.ndim), -1)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class MomentIntervalFormer(nn.Module):
    """Dual-branch continuous-time Transformer and observed-moment channel encoder."""

    def __init__(
        self,
        d_inp,
        d_stat,
        num_classes=1,
        d_model=64,
        d_c=48,
        n_heads=4,
        n_layers=2,
        dropout=0.2,
        use_moments=True,
        mom_dim=14,
        keep_indices=None,
        use_gate=True,
        use_chan_attn=True,
        use_val_norm=False,
        norm_first=True,
        mask_unobs_attn=False,
        shrink_rho=False,
        branch_b_shuffle_only=False,
        shuf_base_seed=777,
        norm_te_scale=None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.has_stat = d_stat > 0
        self.use_moments = use_moments
        self.mom_dim = mom_dim
        self.use_gate = use_gate
        self.use_chan_attn = use_chan_attn
        self.use_val_norm = use_val_norm
        self.mask_unobs_attn = mask_unobs_attn
        self.shrink_rho = shrink_rho
        self.branch_b_shuffle_only = bool(branch_b_shuffle_only)
        self.shuf_base_seed = int(shuf_base_seed)
        self.norm_te_scale = float(norm_te_scale) if norm_te_scale is not None else None
        self._perm_cache = {}

        if keep_indices is not None:
            km = torch.zeros(14, dtype=torch.float32)
            for idx in keep_indices:
                km[idx] = 1.0
            self.register_buffer("keep_mask", km, persistent=False)
        else:
            self.keep_mask = None

        self.val_proj = nn.Linear(d_inp * 2, d_model)
        self.val_norm = nn.LayerNorm(d_model) if use_val_norm else None
        self.time_enc = ContinuousTimeEncoding(d_model)
        self.drop = nn.Dropout(dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

        if self.use_moments:
            self.mom_proj = nn.Sequential(nn.Linear(mom_dim, d_c), nn.LayerNorm(d_c), nn.GELU())
            self.rel_gate = nn.Linear(mom_dim, d_c) if self.use_gate else None
            self.chan_embed = nn.Parameter(torch.zeros(1, d_inp, d_c))
            self.chan_attn = (
                nn.TransformerEncoderLayer(
                    d_model=d_c,
                    nhead=4,
                    dim_feedforward=d_c * 2,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                if self.use_chan_attn
                else None
            )
            self.chan_norm = nn.LayerNorm(d_c)
            self.chan_pool = nn.Linear(d_c, 1, bias=False)

        self.stat_proj = (
            nn.Sequential(nn.Linear(d_stat, 32), nn.GELU(), nn.Dropout(dropout)) if self.has_stat else None
        )
        in_head = d_model + (d_c * 2 if self.use_moments else 0) + (32 if self.has_stat else 0)
        self.head = nn.Sequential(nn.Linear(in_head, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, num_classes))

    @staticmethod
    def compute_descriptors(x, m, t, step_valid, shrink_rho=False):
        dev_type = "cuda" if x.is_cuda else "cpu"
        with torch.amp.autocast(dev_type, enabled=False):
            xf, mf, tf = x.float(), m.float(), t.float()
            bsz, t_len, c_dim = xf.shape
            cnt = mf.sum(dim=1)
            has1 = cnt > 0.5
            has2 = cnt > 1.5
            has3 = cnt > 2.5
            denom = cnt.clamp(min=1.0)

            obs_rate = cnt / float(t_len)
            log_cnt = torch.log1p(cnt) / math.log1p(float(t_len))

            obs_mean = (xf * mf).sum(dim=1) / denom
            diff_x = (xf - obs_mean.unsqueeze(1)) * mf
            var_x = (diff_x ** 2).sum(dim=1) / denom
            obs_std = torch.sqrt(var_x.clamp(min=0.0) + 1e-6) * has1.float()
            obs_min = torch.where(has1, torch.where(mf > 0.5, xf, 1e9).min(dim=1).values, 0.0)
            obs_max = torch.where(has1, torch.where(mf > 0.5, xf, -1e9).max(dim=1).values, 0.0)

            idx = torch.arange(t_len, device=xf.device, dtype=torch.long).view(1, t_len, 1).expand(bsz, t_len, c_dim)
            idx_last = torch.where(mf > 0.5, idx, -1).max(dim=1).values.clamp(min=0)
            idx_first = torch.where(mf > 0.5, idx, t_len).min(dim=1).values.clamp(max=t_len - 1)
            t_exp = tf.unsqueeze(-1).expand(bsz, t_len, c_dim)
            last_val = torch.where(has1, xf.gather(1, idx_last.unsqueeze(1)).squeeze(1), 0.0)

            t_last = t_exp.gather(1, idx_last.unsqueeze(1)).squeeze(1)
            t_first = t_exp.gather(1, idx_first.unsqueeze(1)).squeeze(1)
            t_end = torch.where(step_valid, tf, 0.0).max(dim=1).values.clamp(min=1.0).unsqueeze(1)
            recency = torch.where(has1, (t_end - t_last) / t_end, 1.0).clamp(0.0, 1.0)
            obs_span = torch.where(has2, (t_last - t_first) / t_end, 0.0).clamp(0.0, 1.0)

            prev_idx = torch.cummax(torch.where(mf > 0.5, idx, -1), dim=1).values
            prev_shift = torch.cat(
                [torch.full((bsz, 1, c_dim), -1, device=xf.device, dtype=torch.long), prev_idx[:, :-1, :]], dim=1
            )
            valid_pair = (mf > 0.5) & (prev_shift >= 0)
            t_prev_obs = t_exp.gather(1, prev_shift.clamp(min=0))
            dt_pair = torch.where(valid_pair, (t_exp - t_prev_obs).clamp(min=0.0), 0.0)
            pair_cnt = valid_pair.float().sum(dim=1).clamp(min=1.0)
            dt_mean_raw = dt_pair.sum(dim=1) / pair_cnt
            dt_var_raw = (((dt_pair - dt_mean_raw.unsqueeze(1)) * valid_pair.float()) ** 2).sum(dim=1) / pair_cnt
            dt_std_raw = torch.sqrt(dt_var_raw.clamp(min=0.0) + 1e-8) * has3.float()

            if shrink_rho:
                mean_dt_norm = torch.where(has2, (dt_mean_raw / t_end).clamp(0.0, 1.0), 0.0)
            else:
                mean_dt_norm = torch.where(has2, (dt_mean_raw / t_end).clamp(0.0, 1.0), 1.0)
            std_dt_norm = torch.where(has3, (dt_std_raw / t_end).clamp(0.0, 1.0), 0.0)
            burstiness = torch.where(
                has3, (dt_std_raw - dt_mean_raw) / (dt_std_raw + dt_mean_raw + 1e-6), 0.0
            ).clamp(-1.0, 1.0)

            t_mean_c = (t_exp * mf).sum(dim=1) / denom
            diff_t = (t_exp - t_mean_c.unsqueeze(1)) * mf
            cov_tx = (diff_t * diff_x).sum(dim=1)
            denom_tx = torch.sqrt((diff_t ** 2).sum(dim=1) * (diff_x ** 2).sum(dim=1)).clamp(min=1e-6)
            rho_raw = (cov_tx / denom_tx).clamp(-1.0, 1.0)
            if shrink_rho:
                shrink = (cnt - 2.0).clamp(min=0.0) / denom
                rho_tx = torch.where(has3, rho_raw * shrink, 0.0)
            else:
                rho_tx = torch.where(has2, rho_raw, 0.0)

            t_mid = 0.5 * (t_first + t_last).unsqueeze(1)
            m_early = mf * (t_exp <= t_mid).float()
            m_late = mf * (t_exp > t_mid).float()
            has_both = (m_early.sum(dim=1) > 0.5) & (m_late.sum(dim=1) > 0.5)
            mu_early = (xf * m_early).sum(dim=1) / m_early.sum(dim=1).clamp(min=1.0)
            mu_late = (xf * m_late).sum(dim=1) / m_late.sum(dim=1).clamp(min=1.0)
            half_shift = torch.where(has_both, torch.tanh(0.5 * (mu_late - mu_early)), 0.0)

            return torch.stack(
                [
                    obs_rate,
                    log_cnt,
                    obs_mean,
                    obs_std,
                    obs_min,
                    obs_max,
                    last_val,
                    recency,
                    obs_span,
                    mean_dt_norm,
                    std_dt_norm,
                    burstiness,
                    rho_tx,
                    half_shift,
                ],
                dim=-1,
            )

    def _get_perm_row(self, x_row, m_row, t_row, sv_row):
        nz = torch.nonzero(sv_row, as_tuple=False)
        last_step = int(nz[-1].item()) if nz.numel() > 0 else 0
        t_len = int(x_row.size(0))
        if last_step <= 1:
            return torch.arange(t_len, dtype=torch.long)

        m_count = int(round(float(m_row[: last_step + 1].sum().item())))
        x_sig = int(round(float(x_row[: last_step + 1].abs().sum().item()) * 100.0))
        t_sig = int(round(float(t_row[: last_step + 1].sum().item()) * 10.0))
        key = (last_step, m_count, x_sig, t_sig)
        cached = self._perm_cache.get(key)
        if cached is not None:
            return cached

        seed = (self.shuf_base_seed * 1315423911 + last_step * 10007 + m_count * 97 + x_sig * 31 + t_sig * 17) & 0x7FFFFFFF
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        perm_head = torch.randperm(last_step + 1, generator=gen, dtype=torch.long)
        perm_full = torch.arange(t_len, dtype=torch.long)
        perm_full[: last_step + 1] = perm_head
        if len(self._perm_cache) < 20000:
            self._perm_cache[key] = perm_full
        return perm_full

    def _permute_for_branch_b(self, x, m, t, sv):
        perms = torch.stack(
            [self._get_perm_row(x[i], m[i], t[i], sv[i]) for i in range(x.size(0))],
            dim=0,
        ).to(x.device)
        idx_exp = perms.unsqueeze(-1).expand(-1, -1, x.size(-1))
        x_b = torch.gather(x, 1, idx_exp)
        m_b = torch.gather(m, 1, idx_exp)
        sv_b = m_b.sum(dim=-1) > 0
        if (~sv_b.any(dim=-1)).any():
            sv_b = sv_b.clone()
            sv_b[~sv_b.any(dim=-1), 0] = True
        return x_b, m_b, sv_b

    def forward(self, x, m, t, s, return_attn=False, return_unobs_mass=False):
        sv = m.sum(dim=-1) > 0
        if (~sv.any(dim=-1)).any():
            sv = sv.clone()
            sv[~sv.any(dim=-1), 0] = True

        vp = self.val_proj(torch.cat([x, m], dim=-1))
        if self.val_norm is not None:
            vp = self.val_norm(vp)
        if self.norm_te_scale is not None:
            t_valid = torch.where(sv, t.float(), torch.zeros_like(t, dtype=torch.float32))
            t_end = t_valid.max(dim=1).values.clamp(min=1.0).unsqueeze(1)
            t_te = (t.float() / t_end) * float(self.norm_te_scale)
            te = self.time_enc(t_te).to(vp.dtype)
        else:
            te = self.time_enc(t)
        h = self.drop(vp + te)
        h = self.norm(self.encoder(h, src_key_padding_mask=~sv))
        w = sv.unsqueeze(-1).to(h.dtype)
        h_temp = (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        feats = [h_temp]
        cw = None
        unobs_mass = None

        if self.use_moments:
            if self.branch_b_shuffle_only:
                x_b, m_b, sv_b = self._permute_for_branch_b(x, m, t, sv)
            else:
                x_b, m_b, sv_b = x, m, sv

            desc = self.compute_descriptors(x_b, m_b, t, sv_b, shrink_rho=self.shrink_rho)
            if self.mom_dim == 9:
                desc = desc[:, :, :9]
            elif self.keep_mask is not None:
                desc = desc * self.keep_mask.view(1, 1, 14)
            desc = desc.to(h.dtype)
            zc = self.mom_proj(desc) + self.chan_embed
            if self.use_gate:
                zc = zc * torch.sigmoid(self.rel_gate(desc))
            if self.use_chan_attn:
                zc = self.chan_norm(self.chan_attn(zc))
            else:
                zc = self.chan_norm(zc)

            obs_mask_c = m_b.sum(dim=1) > 0.5
            attn_logits = self.chan_pool(zc).float()
            if self.mask_unobs_attn:
                safe_obs = obs_mask_c.clone()
                empty = ~safe_obs.any(dim=1)
                if empty.any():
                    safe_obs[empty, 0] = True
                attn_logits = attn_logits.masked_fill(~safe_obs.unsqueeze(-1), -1e9)
            cw = torch.softmax(attn_logits, dim=1).to(zc.dtype)
            if return_unobs_mass:
                unobs_mass = (cw.squeeze(-1) * (~obs_mask_c).float()).sum(dim=1)
            h_attn = (zc * cw).sum(dim=1)
            obs_c = obs_mask_c.unsqueeze(-1).to(zc.dtype)
            h_mean = (zc * obs_c).sum(dim=1) / obs_c.sum(dim=1).clamp(min=1.0)
            feats.extend([h_attn, h_mean])

        if self.has_stat:
            feats.append(self.stat_proj(s))
        out = self.head(torch.cat(feats, dim=-1))
        logits = out.squeeze(-1) if self.num_classes == 1 else out
        if return_attn:
            return logits, cw
        if return_unobs_mass:
            return logits, unobs_mass
        return logits


# ---------------------------------------------------------------------------
# Dataset Pipelines (Zero Leakage)
# ---------------------------------------------------------------------------


def ensure_p12(data_root):
    repo_dir = os.path.join(data_root, "Raindrop")
    if not os.path.exists(repo_dir):
        os.makedirs(data_root, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/mims-harvard/Raindrop.git", repo_dir],
            check=True,
        )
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
        subprocess.run([sys.executable, "ParseData.py"], cwd=ps_dir, check=True)
        subprocess.run([sys.executable, "IrregularSampling.py"], cwd=ps_dir, check=False)
        subprocess.run([sys.executable, "remove_outliers.py"], cwd=ps_dir, check=True)
    return dpath


def build_p12_disjoint_cache(data_root):
    cache = os.path.join(data_root, "p12_all_cache.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["X"], d["M"], d["T"], d["S"], d["y"]
    base = ensure_p12(data_root)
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
    os.makedirs(data_root, exist_ok=True)
    np.savez(cache, X=x_arr, M=m_arr, T=t_arr, S=s_arr, y=y)
    return x_arr, m_arr, t_arr, s_arr, y


def resolve_p19_csv(data_root):
    cands = [
        os.path.join(data_root, "p19", "Dataset.csv"),
        "/kaggle/input/prediction-of-sepsis/Dataset.csv",
        "/kaggle/input/datasets/salikhussaini49/prediction-of-sepsis/Dataset.csv",
    ]
    for p in cands:
        if os.path.exists(p):
            return p
    hits = glob.glob("/kaggle/input/**/Dataset.csv", recursive=True)
    if hits:
        return hits[0]
    raise FileNotFoundError("Could not locate P19 Dataset.csv")


def build_p19_cache(data_root):
    cache = os.path.join(data_root, "p19_cache.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["X"], d["M"], d["T"], d["S"], d["y"]
    if pd is None:
        raise ImportError("pandas is required to parse P19 Dataset.csv")
    csv_path = resolve_p19_csv(data_root)
    os.makedirs(data_root, exist_ok=True)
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
    n_stays = int(keep.sum())
    x_arr = np.zeros((n_stays, 60, len(ts_cols)), dtype=np.float32)
    m_arr = np.zeros((n_stays, 60, len(ts_cols)), dtype=np.float32)
    t_arr = np.zeros((n_stays, 60), dtype=np.float32)
    s_arr = np.zeros((n_stays, len(st_cols)), dtype=np.float32)
    y_arr = np.zeros(n_stays, dtype=np.int64)
    j = 0
    for s0, ln in zip(idx_start, counts):
        if 1 < ln < 60:
            xw = vals_all[s0 : s0 + ln]
            mw = (~np.isnan(xw)).astype(np.float32)
            x_arr[j, :ln] = np.nan_to_num(xw, 0.0)
            m_arr[j, :ln] = mw
            t_arr[j, :ln] = np.nan_to_num(t_all[s0 : s0 + ln], 0.0)
            s_arr[j] = np.nan_to_num(st_all[s0], 0.0)
            y_arr[j] = 1 if y_all[s0 : s0 + ln].max() > 0 else 0
            j += 1
    np.savez(cache, X=x_arr, M=m_arr, T=t_arr, S=s_arr, y=y_arr)
    return x_arr, m_arr, t_arr, s_arr, y_arr


def discover_pam_dats(data_root):
    roots = [
        os.path.join(data_root, "pamap2"),
        "/kaggle/input/pamap2",
        "/kaggle/input/datasets/phamson/pamap2",
        "/kaggle/input",
    ]
    for r in roots:
        if r and os.path.isdir(r):
            cands = sorted(glob.glob(os.path.join(r, "**", "*.dat"), recursive=True))
            proto = [p for p in cands if "optional" not in p.lower()]
            pick = proto if len(proto) >= 8 else cands
            if len(pick) >= 8:
                return pick[:8]
    raise FileNotFoundError("Could not locate 8 PAMAP2 .dat files")


def build_pam_nooverlap(data_root, mask_seed=42):
    suffix = "" if mask_seed == 42 else f"_s{mask_seed}"
    cache = os.path.join(data_root, f"pam_no_subj{suffix}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["X"], d["M"], d["T"], d["y"], d["subj"]
    dats = discover_pam_dats(data_root)
    os.makedirs(data_root, exist_ok=True)
    cols = [4, 5, 6, 10, 11, 12, 21, 22, 23, 27, 28, 29, 38, 39, 40, 44, 45]
    keep_acts = {1: 0, 2: 1, 3: 2, 4: 3, 6: 4, 7: 5, 16: 6, 17: 7}
    xs, ms, ts_l, ys, subjs = [], [], [], [], []
    for sid, dfile in enumerate(dats[:8]):
        arr = np.loadtxt(dfile)
        acts = arr[:, 1].astype(int)
        ts = arr[:, 0].astype(np.float32)
        vals = arr[:, cols].astype(np.float32)
        for i in range(0, len(arr) - 600 + 1, 600):
            u, c = np.unique(acts[i : i + 600], return_counts=True)
            maj = int(u[c.argmax()])
            if maj in keep_acts:
                xw = vals[i : i + 600]
                mw = (~np.isnan(xw)).astype(np.float32)
                xs.append(np.nan_to_num(xw, 0.0))
                ms.append(mw)
                ts_l.append((ts[i : i + 600] - ts[i]).astype(np.float32))
                ys.append(keep_acts[maj])
                subjs.append(sid)
    x_arr = np.stack(xs).astype(np.float32)
    m_arr = np.stack(ms).astype(np.float32)
    t_arr = np.stack(ts_l).astype(np.float32)
    y_arr = np.array(ys, dtype=np.int64)
    subj_arr = np.array(subjs, dtype=np.int64)
    rng = np.random.RandomState(mask_seed)
    m_arr = m_arr * (rng.rand(*m_arr.shape) >= 0.6).astype(np.float32)
    x_arr = x_arr * m_arr
    np.savez(cache, X=x_arr, M=m_arr, T=t_arr, y=y_arr, subj=subj_arr)
    return x_arr, m_arr, t_arr, y_arr, subj_arr


def standardize_splits(xtr, mtr, ttr, str_, ytr, xva, mva, tva, sva, yva, xte, mte, tte, ste, yte):
    obs_cnt = np.maximum(mtr.sum(axis=(0, 1)), 1.0)
    mf = (xtr * mtr).sum(axis=(0, 1)) / obs_cnt
    stdf = np.sqrt((((xtr - mf) * mtr) ** 2).sum(axis=(0, 1)) / obs_cnt)
    stdf = np.where(stdf < 1e-6, 1.0, stdf)
    has_s = str_.shape[-1] > 0
    if has_s:
        ms, ss = str_.mean(axis=0), str_.std(axis=0)
        ss = np.where(ss < 1e-6, 1.0, ss)

    def _norm(xa, ma, sa):
        xn = np.nan_to_num(np.where(ma > 0, (xa - mf) / stdf, 0.0).astype(np.float32), 0.0)
        sn = np.nan_to_num(((sa - ms) / ss).astype(np.float32), 0.0) if has_s else sa
        return xn, ma, sn

    xtr, mtr, str_ = _norm(xtr, mtr, str_)
    xva, mva, sva = _norm(xva, mva, sva)
    xte, mte, ste = _norm(xte, mte, ste)
    return (
        (xtr, mtr, ttr, str_, ytr),
        (xva, mva, tva, sva, yva),
        (xte, mte, tte, ste, yte),
        xtr.shape[-1],
        str_.shape[-1],
    )


def disjoint_5fold_indices(y, split_idx_1based):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(y)), y))
    trainval_idx, ite = folds[split_idx_1based - 1]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=42 + split_idx_1based)
    tr_rel, va_rel = next(sss.split(np.zeros(len(trainval_idx)), y[trainval_idx]))
    return trainval_idx[tr_rel], trainval_idx[va_rel], ite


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


def permute_dt_schedule(x, m, t, seed=42):
    rng = np.random.RandomState(seed)
    bsz = x.shape[0]
    x_new = np.zeros_like(x)
    m_new = np.zeros_like(m)
    for i in range(bsz):
        last_step = int(np.where(m[i].sum(axis=-1) > 0)[0].max()) if m[i].sum() > 0 else 0
        if last_step <= 1:
            x_new[i] = x[i]
            m_new[i] = m[i]
            continue
        perm = rng.permutation(last_step + 1)
        x_new[i, : last_step + 1] = x[i, perm]
        m_new[i, : last_step + 1] = m[i, perm]
    return x_new, m_new, t.copy()


# ---------------------------------------------------------------------------
# Calibration & Summary Metrics
# ---------------------------------------------------------------------------


def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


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
