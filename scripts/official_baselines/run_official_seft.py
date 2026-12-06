# -*- coding: utf-8 -*-
"""Official GitHub SeFT (BorgwardtLab/Set_Functions_for_Time_Series) Verification on Kaggle GPU.

Runs verbatim DeepSetAttentionModel across all 5 Record-Disjoint PhysioNet 2012 folds
(N=11,988, zero overlap, fold-internal train-only standardization, seeds 43..47).
Check 0 (Ours-9D Fold-1 parity) executes in an isolated PyTorch child process before
importing TensorFlow so PyTorch and TF never contend for GPU VRAM.
"""

import json
import math
import os
import subprocess
import sys
import time
import traceback
import zipfile

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
from scipy.stats import t as t_dist
from scipy.stats import ttest_rel
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

T_START = time.time()
OUT_DIR = os.environ.get("IMTS_OUT_DIR") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "./results/official_baselines")
WORK_DIR = os.environ.get("IMTS_WORK_DIR") or ("/tmp" if os.path.isdir("/kaggle/working") else os.path.join(OUT_DIR, ".cache"))
SUMMARY_PATH = os.path.join(OUT_DIR, "official_seft_results.json")
OOF_PATH = os.path.join(OUT_DIR, "official_seft_oof.npz")
REPO_ROOT = os.environ.get("IMTS_REPO_ROOT") or os.path.join(WORK_DIR, "official_repos")
DATA_ROOT = os.environ.get("IMTS_DATA_ROOT") or os.path.join(WORK_DIR, "imts_data")
CACHE_PATH = os.path.join(DATA_ROOT, "p12_all_cache.npz")

OURS9D_DISJOINT_REF = {
    "raw1": [85.2508, 86.3180, 85.6586, 86.1245, 85.6082],
    "raw2": [51.8854, 56.0818, 50.5195, 56.2935, 55.5818],
    "sec_per_fold": 39.3,
    "params": 106369,
}

SEFT_COMPACT_REF = {
    "raw1": [83.5260, 85.2070, 82.5806, 84.4924, 83.4322],
    "raw2": [45.4483, 51.5254, 44.8133, 51.5228, 49.0591],
    "sec_per_fold": 61.8,
    "params": 92289,
}


def elapsed_min():
    return (time.time() - T_START) / 60.0


def save_summary(summary):
    summary["elapsed_min"] = round(elapsed_min(), 2)
    os.makedirs(os.path.dirname(SUMMARY_PATH), exist_ok=True)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def clone_repo(url, dest_dir):
    if not os.path.exists(dest_dir):
        os.makedirs(os.path.dirname(dest_dir), exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", url, dest_dir], check=True)
    return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=dest_dir).decode().strip()


def ensure_p12():
    dpath = os.path.join(REPO_ROOT, "Raindrop", "P12data")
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


def build_p12_disjoint_cache(cache=CACHE_PATH):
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


def load_p12_disjoint(split_idx_1based):
    X, M, T, S, y = build_p12_disjoint_cache()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    trainval_idx, ite = list(skf.split(np.zeros(len(y)), y))[split_idx_1based - 1]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=42 + split_idx_1based)
    tr_rel, va_rel = next(sss.split(np.zeros(len(trainval_idx)), y[trainval_idx]))
    itr, iva = trainval_idx[tr_rel], trainval_idx[va_rel]
    return _standardize_splits(
        X[itr], M[itr], T[itr], S[itr], y[itr],
        X[iva], M[iva], T[iva], S[iva], y[iva],
        X[ite], M[ite], T[ite], S[ite], y[ite],
    )


CHECK0_CHILD_CODE = r'''# -*- coding: utf-8 -*-
import json, math, os, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

d = np.load(os.environ.get("IMTS_CACHE_PATH", "/tmp/imts_data/p12_all_cache.npz"))
X, M, T, S, y = d["X"], d["M"], d["T"], d["S"], d["y"]
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trainval_idx, ite = list(skf.split(np.zeros(len(y)), y))[0]
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=43)
tr_rel, va_rel = next(sss.split(np.zeros(len(trainval_idx)), y[trainval_idx]))
itr, iva = trainval_idx[tr_rel], trainval_idx[va_rel]

obs_cnt = np.maximum(M[itr].sum(axis=(0, 1)), 1.0)
mf = (X[itr] * M[itr]).sum(axis=(0, 1)) / obs_cnt
stdf = np.sqrt((((X[itr] - mf) * M[itr]) ** 2).sum(axis=(0, 1)) / obs_cnt)
stdf = np.where(stdf < 1e-6, 1.0, stdf)
ms, ss = S[itr].mean(axis=0), S[itr].std(axis=0)
ss = np.where(ss < 1e-6, 1.0, ss)

def mk(idx):
    Xn = np.nan_to_num(np.where(M[idx] > 0, (X[idx] - mf) / stdf, 0.0).astype(np.float32), 0.0)
    Sn = np.nan_to_num(((S[idx] - ms) / ss).astype(np.float32), 0.0)
    return Xn, M[idx], T[idx], Sn, y[idx]

tr, va, te = mk(itr), mk(iva), mk(ite)

class ContinuousTimeEncoding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        half = d_model // 2
        self.register_buffer("div", torch.exp(torch.arange(0, half, dtype=torch.float32) * (-math.log(10000.0) / max(half, 1))), persistent=False)
    def forward(self, t):
        ang = t.unsqueeze(-1) * self.div.view(*([1] * t.ndim), -1)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

class MIF9D(nn.Module):
    def __init__(self, d_inp=36, d_stat=9, d_model=64, d_c=48):
        super().__init__()
        self.val_proj = nn.Linear(d_inp * 2, d_model)
        self.time_enc = ContinuousTimeEncoding(d_model)
        self.drop = nn.Dropout(0.2)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model, 4, d_model * 2, 0.2, "gelu", batch_first=True, norm_first=True), 2)
        self.norm = nn.LayerNorm(d_model)
        self.mom_proj = nn.Sequential(nn.Linear(9, d_c), nn.LayerNorm(d_c), nn.GELU())
        self.rel_gate = nn.Linear(9, d_c)
        self.chan_embed = nn.Parameter(torch.zeros(1, d_inp, d_c))
        self.chan_attn = nn.TransformerEncoderLayer(d_c, 4, d_c * 2, 0.2, "gelu", batch_first=True, norm_first=True)
        self.chan_norm = nn.LayerNorm(d_c)
        self.chan_pool = nn.Linear(d_c, 1, bias=False)
        self.stat_proj = nn.Sequential(nn.Linear(d_stat, 32), nn.GELU(), nn.Dropout(0.2))
        self.head = nn.Sequential(nn.Linear(d_model + d_c * 2 + 32, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))

    @staticmethod
    def desc9(x, m, t, sv):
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
            t_end = torch.where(sv, tf, 0.0).max(dim=1).values.clamp(min=1.0).unsqueeze(1)
            rec = torch.where(has1, (t_end - t_l) / t_end, 1.0).clamp(0.0, 1.0)
            spn = torch.where(has2, (t_l - t_f) / t_end, 0.0).clamp(0.0, 1.0)
            return torch.stack([cnt / float(T_l), torch.log1p(cnt) / math.log1p(float(T_l)), obs_mean, obs_std, obs_min, obs_max, last_v, rec, spn], dim=-1)

    def forward(self, x, m, t, s):
        sv = m.sum(dim=-1) > 0
        if (~sv.any(dim=-1)).any():
            sv = sv.clone(); sv[~sv.any(dim=-1), 0] = True
        h = self.norm(self.encoder(self.drop(self.val_proj(torch.cat([x, m], dim=-1)) + self.time_enc(t)), src_key_padding_mask=~sv))
        w = sv.unsqueeze(-1).to(h.dtype)
        ht = (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        d9 = self.desc9(x, m, t, sv).to(h.dtype)
        zc = self.chan_norm(self.chan_attn((self.mom_proj(d9) + self.chan_embed) * torch.sigmoid(self.rel_gate(d9))))
        cw = torch.softmax(self.chan_pool(zc).float(), dim=1).to(zc.dtype)
        oc = (m.sum(dim=1) > 0.5).unsqueeze(-1).to(zc.dtype)
        return self.head(torch.cat([ht, (zc * cw).sum(dim=1), (zc * oc).sum(dim=1) / oc.sum(dim=1).clamp(min=1.0), self.stat_proj(s)], dim=-1)).squeeze(-1)

np.random.seed(43); torch.manual_seed(43); torch.cuda.manual_seed_all(43)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mdl = MIF9D().to(dev)
tr_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in tr]), batch_size=128, shuffle=True)
va_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in va]), batch_size=256, shuffle=False)
te_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in te]), batch_size=256, shuffle=False)
opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-5)
pos_w = float((tr[4] == 0).sum()) / max(float((tr[4] == 1).sum()), 1.0)
crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=dev))
scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

def _ev(ld):
    mdl.eval(); ps, ys = [], []
    with torch.no_grad():
        for xb, mb, tb, sb, yb in ld:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                logits = mdl(xb.to(dev), mb.to(dev), tb.to(dev), sb.to(dev))
            ps.append(torch.sigmoid(logits.float()).cpu().numpy()); ys.append(yb.numpy())
    p, ya = np.concatenate(ps), np.concatenate(ys)
    return roc_auc_score(ya, p) * 100.0, average_precision_score(ya, p) * 100.0

best_v, best_st, t0 = -1.0, None, time.time()
for _ in range(20):
    mdl.train()
    for xb, mb, tb, sb, yb in tr_ld:
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
            loss = crit(mdl(xb.to(dev), mb.to(dev), tb.to(dev), sb.to(dev)), yb.float().to(dev))
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0); scaler.step(opt); scaler.update()
    sched.step()
    v1, _ = _ev(va_ld)
    if v1 > best_v:
        best_v = v1; best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
mdl.load_state_dict(best_st)
t1, t2 = _ev(te_ld)
out = {
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    "torch_version": torch.__version__,
    "params": int(sum(p.numel() for p in mdl.parameters() if p.requires_grad)),
    "auroc": round(float(t1), 4), "ref_auroc": 85.2508, "diff_auroc": round(float(t1 - 85.2508), 4),
    "auprc": round(float(t2), 4), "ref_auprc": 51.8854, "diff_auprc": round(float(t2 - 51.8854), 4),
    "sec": round(time.time() - t0, 1),
}
with open(os.environ.get("IMTS_CHECK0_JSON", "/tmp/check0_parity.json"), "w", encoding="utf-8") as f:
    json.dump(out, f)
'''


def run_check0_subprocess():
    build_p12_disjoint_cache()
    os.makedirs(WORK_DIR, exist_ok=True)
    p_script = os.path.join(WORK_DIR, "check0_parity_worker.py")
    chk_json = os.path.join(WORK_DIR, "check0_parity.json")
    with open(p_script, "w", encoding="utf-8") as f:
        f.write(CHECK0_CHILD_CODE)
    env = os.environ.copy()
    env["IMTS_CACHE_PATH"] = CACHE_PATH
    env["IMTS_CHECK0_JSON"] = chk_json
    subprocess.run([sys.executable, p_script], env=env, check=True)
    with open(chk_json, "r", encoding="utf-8") as f:
        return json.load(f)


def patch_seft_repo(seft_root):
    # 1) Avoid importing unrelated legacy TF1 models (phased_lstm -> tensorflow.nn.rnn_cell)
    init_path = os.path.join(seft_root, "seft", "models", "__init__.py")
    with open(init_path, "w", encoding="utf-8") as f:
        f.write(
            "\"\"\"Patched package init exporting only DeepSetAttentionModel for TF2.\"\"\"\n"
            "from .deep_set_attention import DeepSetAttentionModel\n"
            "__all__ = ['DeepSetAttentionModel']\n"
        )

    # 2) Minimal TF2 compatibility shims on deep_set_attention.py (zero math changes)
    dsa_path = os.path.join(seft_root, "seft", "models", "deep_set_attention.py")
    with open(dsa_path, "r", encoding="utf-8") as f:
        txt = f.read()
    txt = txt.replace(
        "from tensorflow.python.framework.smart_cond import smart_cond",
        "try:\n    from tensorflow.python.framework.smart_cond import smart_cond\nexcept Exception:\n    def smart_cond(pred, true_fn, false_fn):\n        return tf.cond(tf.cast(pred, tf.bool), true_fn, false_fn)",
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
    print("[*] Dedicated Official SeFT Benchmark started", flush=True)
    os.makedirs(REPO_ROOT, exist_ok=True)
    repo_shas = {
        "Raindrop": clone_repo("https://github.com/mims-harvard/Raindrop.git", os.path.join(REPO_ROOT, "Raindrop")),
        "SeFT": clone_repo(
            "https://github.com/BorgwardtLab/Set_Functions_for_Time_Series.git",
            os.path.join(REPO_ROOT, "SeFT"),
        ),
    }

    summary = {
        "gpu": "",
        "torch_version": "",
        "tf_version": "",
        "tf_gpus": [],
        "repo_shas": repo_shas,
        "references": {"Ours-9D": OURS9D_DISJOINT_REF, "SeFT-Compact": SEFT_COMPACT_REF},
        "check0_parity_fold1": {},
        "folds_in_progress": {},
        "models": {},
        "errors": {},
    }
    save_summary(summary)

    # Check 0 in isolated PyTorch child process
    print("\n=== Check 0: Fold-1 Disjoint P12 Parity Check (Ours-9D, isolated PyTorch) ===", flush=True)
    chk0 = run_check0_subprocess()
    summary["gpu"] = chk0.pop("gpu", "unknown")
    summary["torch_version"] = chk0.pop("torch_version", "unknown")
    summary["check0_parity_fold1"] = chk0
    save_summary(summary)
    print(
        f"  [Parity F1 | Ours-9D] AUROC={chk0['auroc']:.4f} (diff {chk0['diff_auroc']:+.4f}) | "
        f"AUPRC={chk0['auprc']:.4f} (diff {chk0['diff_auprc']:+.4f}) | {chk0['sec']}s",
        flush=True,
    )

    # Ensure tf-keras is present BEFORE importing tensorflow so TF_USE_LEGACY_KERAS=1 binds Keras 2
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

    summary["tf_version"] = tf.__version__
    summary["tf_gpus"] = [g.name for g in tf.config.list_physical_devices("GPU")]
    save_summary(summary)
    print(f"[*] TF={tf.__version__} | GPUs={summary['tf_gpus']} | SeFT SHA={repo_shas['SeFT']}", flush=True)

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
    smk_params = int(sum(np.prod(v.shape) for v in m_smk.trainable_variables))
    print(f"  [SeFT Smoke OK] params={smk_params:,}", flush=True)

    bname = "SeFT-Official"
    records = []
    oof_ps = []
    summary["folds_in_progress"][bname] = records
    n_params = smk_params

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
        save_summary(summary)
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
        "repo_sha": repo_shas["SeFT"],
        "protocol": "DeepSetAttentionModel,phi=4x128,psi=2x64,4heads,bs=128,ep=20,Adam1e-3",
        "vs_ours9d": _cmp("Ours-9D", OURS9D_DISJOINT_REF["raw1"], OURS9D_DISJOINT_REF["raw2"]),
        "vs_compact": _cmp("SeFT-Compact", SEFT_COMPACT_REF["raw1"], SEFT_COMPACT_REF["raw2"]),
    }
    np.savez_compressed(OOF_PATH, seft_official=np.concatenate(oof_ps, axis=0))
    save_summary(summary)
    print(f"--> [{bname}] params={n_params:,} | AUROC={m1:.2f}±{s1:.2f} | AUPRC={m2:.2f}±{s2:.2f} | {elapsed_min():.2f}m", flush=True)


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
        SUMMARY_PATH = os.path.join(OUT_DIR, "official_seft_results.json")
        OOF_PATH = os.path.join(OUT_DIR, "official_seft_oof.npz")
    if args.repo_root:
        REPO_ROOT = args.repo_root
        os.environ["IMTS_REPO_ROOT"] = REPO_ROOT
    if args.data_root:
        DATA_ROOT = args.data_root
        CACHE_PATH = os.path.join(DATA_ROOT, "p12_all_cache.npz")
        os.environ["IMTS_DATA_ROOT"] = DATA_ROOT
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(WORK_DIR, exist_ok=True)
    try:
        main()
    except Exception as e:
        if os.path.exists(SUMMARY_PATH):
            with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
                s = json.load(f)
        else:
            s = {"errors": {}}
        s.setdefault("errors", {})["SeFT-Official"] = traceback.format_exc()
        save_summary(s)
        raise
