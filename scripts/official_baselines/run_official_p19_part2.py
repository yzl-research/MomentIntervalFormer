# -*- coding: utf-8 -*-
"""Wave 2B: Official Hi-Patch on Record-Disjoint P19 (5-Fold CV, Dual T4 Parallel).

Runs qianlima-lab/Hi-Patch (Hi_Patch, static=True, d_static=6) on the exact same
Record-Disjoint P19 5-Fold splits (N=39,088, T=60, C=34, D_s=6, seeds 43..47)
as Wave 2A (SeFT, mTAND+Static, Warpformer+Static, Raindrop_v2).
"""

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
SUMMARY_PATH = os.path.join(OUT_DIR, "official_p19_hipatch_f123_results.json")
OOF_PATH = os.path.join(OUT_DIR, "official_p19_hipatch_f123_oof.npz")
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


def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_params(mdl):
    return int(sum(p.numel() for p in mdl.parameters() if p.requires_grad))


def compute_metrics(y_true, y_prob):
    p = np.nan_to_num(y_prob.astype(np.float64), nan=0.5, posinf=1.0, neginf=0.0)
    return (
        float(roc_auc_score(y_true, p) * 100.0),
        float(average_precision_score(y_true, p) * 100.0),
        float(brier_score_loss(y_true, np.clip(p, 0.0, 1.0))),
    )


def summarize_5fold(m1_l, m2_l, br_l):
    a1 = np.array(m1_l, dtype=np.float64)
    a2 = np.array(m2_l, dtype=np.float64)
    ab = np.array(br_l, dtype=np.float64)
    n = len(a1)
    m1, m2, mb = float(a1.mean()), float(a2.mean()), float(ab.mean())
    s1 = float(a1.std(ddof=1)) if n > 1 else 0.0
    s2 = float(a2.std(ddof=1)) if n > 1 else 0.0
    sb = float(ab.std(ddof=1)) if n > 1 else 0.0
    tc = float(t_dist.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    c1 = tc * s1 / math.sqrt(n) if n > 1 else 0.0
    c2 = tc * s2 / math.sqrt(n) if n > 1 else 0.0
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


def ensure_packages():
    installed = {}
    for pkg, imp in [("einops", "einops"), ("torch_geometric", "torch_geometric")]:
        try:
            mod = __import__(imp)
            installed[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
            mod = __import__(imp)
            installed[pkg] = getattr(mod, "__version__", "unknown")
    return installed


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


def resolve_p19_csv():
    for p in (
        "/kaggle/input/prediction-of-sepsis/Dataset.csv",
        "/kaggle/input/datasets/salikhussaini49/prediction-of-sepsis/Dataset.csv",
    ):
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
    import pandas as pd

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


def load_p19_disjoint(split_idx_1based):
    X, M, T, S, y = build_p19_cache()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(y)), y))
    trainval_idx, ite = folds[split_idx_1based - 1]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=42 + split_idx_1based)
    tr_rel, va_rel = next(sss.split(np.zeros(len(trainval_idx)), y[trainval_idx]))
    itr, iva = trainval_idx[tr_rel], trainval_idx[va_rel]
    return _standardize_splits(
        X[itr], M[itr], T[itr], S[itr], y[itr],
        X[iva], M[iva], T[iva], S[iva], y[iva],
        X[ite], M[ite], T[ite], S[ite], y[ite],
    )


def layer_of_patches(n_patch):
    if n_patch <= 1:
        return 1
    if n_patch % 2 == 0:
        return 1 + layer_of_patches(n_patch // 2)
    return layer_of_patches(n_patch + 1)


def build_official_hipatch_p19(d_inp, d_stat, device):
    inject_torch_scatter_shim()
    hp_root = os.path.join(REPO_ROOT, "Hi-Patch")
    hp_pkg = os.path.join(hp_root, "Hi-Patch")
    for p in (hp_root, hp_pkg):
        if p not in sys.path:
            sys.path.insert(0, p)
    hipatch_py = os.path.join(hp_pkg, "model", "hipatch.py")
    if os.path.exists(hipatch_py):
        with open(hipatch_py, "r", encoding="utf-8") as f:
            hp_src = f.read()
        if "return torch.squeeze(x)" in hp_src:
            with open(hipatch_py, "w", encoding="utf-8") as f:
                f.write(hp_src.replace("return torch.squeeze(x)", "return x.squeeze(2)"))
    from model.hipatch import Hi_Patch

    npatch = 10
    args = SimpleNamespace(
        dataset="P19",
        ndim=d_inp,
        d_static=d_stat,
        n_class=2,
        history=60,
        patch_size=6.0,
        stride=6.0,
        npatch=npatch,
        patch_layer=layer_of_patches(npatch),
        scale_patch_size=6.0 / 60.0,
        hid_dim=64,
        nhead=1,
        nlayer=1,
        alpha=1.0,
        res=1.0,
        task="classification",
        device=device,
    )
    return Hi_Patch(args).to(device)


def pack_hipatch_batch(xb, mb, tb, t_max, npatch=10):
    B, T, N = xb.shape
    t_norm = torch.clamp(tb.float() / float(max(t_max, 1.0)), 0.0, 1.0)
    sv = mb.sum(dim=-1) > 0
    t_adj = torch.where((t_norm == 0.0) & sv, torch.full_like(t_norm, 1e-4), t_norm)

    idx_t = torch.arange(T, device=xb.device, dtype=torch.long).view(1, 1, T)
    patch_step_masks = []
    for p in range(npatch):
        st = float(p) / float(npatch)
        ed = float(p + 1) / float(npatch)
        patch_step_masks.append(sv & (t_adj > st) & (t_adj <= ed))
    bm = torch.stack(patch_step_masks, dim=1)
    max_len = max(int(bm.sum(dim=-1).max().item()), 1)

    sort_key = torch.where(bm, idx_t, T + 1)
    gather_idx = sort_key.topk(max_len, dim=-1, largest=False).indices
    valid_l = bm.gather(-1, gather_idx).float()

    g_x = gather_idx.unsqueeze(-1).expand(B, npatch, max_len, N)
    x_exp = xb.float().unsqueeze(1).expand(B, npatch, T, N)
    m_exp = mb.float().unsqueeze(1).expand(B, npatch, T, N)
    t_exp = t_adj.unsqueeze(1).expand(B, npatch, T)

    m_p = m_exp.gather(2, g_x) * valid_l.unsqueeze(-1)
    x_p = x_exp.gather(2, g_x) * m_p
    t_p = (t_exp.gather(2, gather_idx) * valid_l).unsqueeze(-1).expand(B, npatch, max_len, N)
    return x_p.contiguous(), t_p.contiguous(), m_p.contiguous()


def run_hipatch_fold(fold_idx, tr, va, te, di, ds, device, epochs=20, bs=32, lr=1e-3, log_prefix="[GPU]"):
    seed = SEEDS[fold_idx - 1]
    seed_everything(seed)
    t_max = max(float(tr[2].max()), 1.0)
    tr_ds = TensorDataset(*[torch.from_numpy(a) for a in tr])
    va_ds = TensorDataset(*[torch.from_numpy(a) for a in va])
    te_ds = TensorDataset(*[torch.from_numpy(a) for a in te])

    def _run_with_bs(eff_bs):
        accum = max(1, bs // eff_bs)
        mdl = build_official_hipatch_p19(di, ds, device)
        n_params = count_params(mdl)
        tr_ld = DataLoader(tr_ds, batch_size=eff_bs, shuffle=True)
        va_ld = DataLoader(va_ds, batch_size=max(eff_bs * 2, 32), shuffle=False)
        te_ld = DataLoader(te_ds, batch_size=max(eff_bs * 2, 32), shuffle=False)

        opt = torch.optim.Adam(mdl.parameters(), lr=lr)
        ytr = tr[4]
        pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
        crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], device=device))

        def _eval(ld):
            mdl.eval()
            ps, ys = [], []
            with torch.no_grad():
                for xb, mb, tb, sb, yb in ld:
                    xp, tp, mp = pack_hipatch_batch(xb.to(device), mb.to(device), tb.to(device), t_max)
                    logits = mdl.classification(xp, tp, mp, sb.float().to(device))
                    ps.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
                    ys.append(yb.numpy())
            return np.concatenate(ps), np.concatenate(ys)

        best_v, best_st = -1.0, None
        t0 = time.time()
        for ep in range(1, epochs + 1):
            ep_t0 = time.time()
            mdl.train()
            opt.zero_grad(set_to_none=True)
            for bi, (xb, mb, tb, sb, yb) in enumerate(tr_ld):
                xp, tp, mp = pack_hipatch_batch(xb.to(device), mb.to(device), tb.to(device), t_max)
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
                print(f"{log_prefix} [Hi-Patch-Official F{fold_idx} ep {ep:2d}/20] Val={v1:.2f}% ({time.time() - ep_t0:.1f}s)", flush=True)
        mdl.load_state_dict(best_st)
        pte, yte = _eval(te_ld)
        t1, t2, br = compute_metrics(yte, pte)
        return {
            "fold": fold_idx, "seed": seed, "val_auroc": round(best_v, 4),
            "auroc": round(t1, 4), "auprc": round(t2, 4), "brier": round(br, 5),
            "sec": round(time.time() - t0, 1), "eff_bs": eff_bs, "params": n_params,
        }, pte

    try:
        return _run_with_bs(bs)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(f"{log_prefix} [WARN] Hi-Patch CUDA OOM at bs={bs}; falling back to {max(bs // 2, 8)}", flush=True)
        return _run_with_bs(max(bs // 2, 8))


def gpu_worker(gpu_idx, fold_list, out_json, oof_npz):
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_idx)
        dev = torch.device(f"cuda:{gpu_idx}")
    else:
        dev = torch.device("cpu")
    res = {"gpu": gpu_idx, "folds": [], "errors": {}}
    oofs = {}
    for f_idx in fold_list:
        try:
            tr, va, te, di, ds = load_p19_disjoint(f_idx)
            rec, probs = run_hipatch_fold(f_idx, tr, va, te, di, ds, dev, log_prefix=f"[GPU{gpu_idx}]")
            res["folds"].append(rec)
            oofs[f"HiPatch_f{f_idx}"] = probs
            print(f"[GPU{gpu_idx}] [Hi-Patch-Official | F{f_idx}/5] AUROC={rec['auroc']:.2f}% AUPRC={rec['auprc']:.2f}% ({rec['sec']:.1f}s)", flush=True)
        except Exception:
            res["errors"][f"HiPatch_f{f_idx}"] = traceback.format_exc()
            print(f"[GPU{gpu_idx}] ERR Hi-Patch F{f_idx}:\n{res['errors'][f'HiPatch_f{f_idx}']}", flush=True)
        save_json(out_json, res)
        if oofs:
            np.savez_compressed(oof_npz, **oofs)


def main():
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)]
    pkgs = ensure_packages()
    sha = clone_repo("https://github.com/qianlima-lab/Hi-Patch.git", os.path.join(REPO_ROOT, "Hi-Patch"))
    print(f"[*] Wave 2B: Official Hi-Patch P19 | GPUs={n_gpus} {gpu_names} | Hi-Patch SHA={sha} | pkgs={pkgs}", flush=True)

    # Prebuild P19 cache + B=4 and B=1 smoke forward/backward check
    tr1, _, _, di1, ds1 = load_p19_disjoint(1)
    dev0 = torch.device("cuda:0" if n_gpus > 0 else "cpu")
    t_max1 = max(float(tr1[2].max()), 1.0)
    m_smk = build_official_hipatch_p19(di1, ds1, dev0)
    for bsz in (4, 1):
        xp0, tp0, mp0 = pack_hipatch_batch(
            torch.from_numpy(tr1[0][:bsz]).to(dev0),
            torch.from_numpy(tr1[1][:bsz]).to(dev0),
            torch.from_numpy(tr1[2][:bsz]).to(dev0),
            t_max1,
        )
        out_smk = m_smk.classification(xp0, tp0, mp0, torch.from_numpy(tr1[3][:bsz]).to(dev0))
        out_smk.sum().backward()
        assert out_smk.shape == (bsz, 2), f"Unexpected smoke shape for B={bsz}: {out_smk.shape}"
        del out_smk, xp0, tp0, mp0
    smk_params = count_params(m_smk)
    print(f"[*] Hi-Patch-Official smoke OK (B=4 & B=1): params={smk_params:,d}", flush=True)
    del m_smk
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out0, out1 = os.path.join(OUT_DIR, "p19_hp_gpu0.json"), os.path.join(OUT_DIR, "p19_hp_gpu1.json")
    oof0, oof1 = os.path.join(OUT_DIR, "p19_hp_oof_gpu0.npz"), os.path.join(OUT_DIR, "p19_hp_oof_gpu1.npz")

    if n_gpus >= 2:
        ctx = mp.get_context("spawn")
        p0 = ctx.Process(target=gpu_worker, args=(0, [1, 2], out0, oof0))
        p1 = ctx.Process(target=gpu_worker, args=(1, [3], out1, oof1))
        p0.start()
        p1.start()
        p0.join()
        p1.join()
    else:
        gpu_worker(0, [1, 2, 3], out0, oof0)

    folds, errors = [], {}
    for p in (out0, out1):
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            folds.extend(d.get("folds", []))
            errors.update(d.get("errors", {}))

    folds_sorted = sorted(folds, key=lambda r: r["fold"])
    models_summary = {}
    if folds_sorted:
        m1_l = [r["auroc"] for r in folds_sorted]
        m2_l = [r["auprc"] for r in folds_sorted]
        br_l = [r["brier"] for r in folds_sorted]
        t_l = [r["sec"] for r in folds_sorted]
        s = summarize_5fold(m1_l, m2_l, br_l)
        s["params"] = folds_sorted[0]["params"]
        s["sec_per_fold"] = round(float(np.mean(t_l)), 1)
        s["folds"] = folds_sorted
        s["vs_ours9d"] = paired_compare("Ours-9D", OURS9D_P19_REF["raw1"], OURS9D_P19_REF["raw2"], m1_l, m2_l)
        s["vs_ours14d"] = paired_compare("Ours-14D", OURS14D_P19_REF["raw1"], OURS14D_P19_REF["raw2"], m1_l, m2_l)
        models_summary["Hi-Patch-Official"] = s

    all_oofs = {}
    for op in (oof0, oof1):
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
        "gpu_names": gpu_names,
        "torch_version": torch.__version__,
        "packages": pkgs,
        "repo_shas": {"Hi-Patch": sha},
        "references": {"Ours-9D": OURS9D_P19_REF, "Ours-14D": OURS14D_P19_REF},
        "models": models_summary,
        "errors": errors,
    }
    save_json(SUMMARY_PATH, summary)
    if "Hi-Patch-Official" in models_summary:
        s = models_summary["Hi-Patch-Official"]
        print(
            f"\n--> [Wave 2B Hi-Patch-Official | P19] folds={s['n_folds']}/5 | "
            f"AUROC={s['m1']:.2f}±{s['s1']:.2f} | AUPRC={s['m2']:.2f}±{s['s2']:.2f} | "
            f"{s['sec_per_fold']:.1f}s/fold | total={elapsed_min():.1f}m",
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
        SUMMARY_PATH = os.path.join(OUT_DIR, "official_p19_hipatch_f123_results.json")
        OOF_PATH = os.path.join(OUT_DIR, "official_p19_hipatch_f123_oof.npz")
    if args.repo_root:
        REPO_ROOT = args.repo_root
        os.environ["IMTS_REPO_ROOT"] = REPO_ROOT
    if args.data_root:
        DATA_ROOT = args.data_root
        P19_CACHE = os.path.join(DATA_ROOT, "p19_cache.npz")
        os.environ["IMTS_DATA_ROOT"] = DATA_ROOT
    os.makedirs(OUT_DIR, exist_ok=True)
    main()
