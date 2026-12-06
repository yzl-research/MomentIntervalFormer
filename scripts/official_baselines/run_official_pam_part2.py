# -*- coding: utf-8 -*-
"""Wave 3B: Official Hi-Patch on PAM-NoOverlap (5-Fold) & PAM-LOSO (8-Fold), Dual T4.

Runs qianlima-lab/Hi-Patch (Hi_Patch, static=False, d_static=0, n_classes=8) with
upstream B=1 squeeze bugfix (x.squeeze(2)) on exact same PAMAP2 splits as Wave 3A.
"""

import gc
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

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import t as t_dist
from scipy.stats import ttest_rel
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

T_START = time.time()
OUT_DIR = os.environ.get("IMTS_OUT_DIR") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "./results/official_baselines")
WORK_DIR = os.environ.get("IMTS_WORK_DIR") or ("/tmp" if os.path.isdir("/kaggle/working") else os.path.join(OUT_DIR, ".cache"))
SUMMARY_PATH = os.path.join(OUT_DIR, "official_pam_hipatch_results.json")
OOF_PATH = os.path.join(OUT_DIR, "official_pam_hipatch_oof.npz")
REPO_ROOT = os.environ.get("IMTS_REPO_ROOT") or os.path.join(WORK_DIR, "official_repos")
DATA_ROOT = os.environ.get("IMTS_DATA_ROOT") or os.path.join(WORK_DIR, "imts_data")
PAM_CACHE = os.path.join(DATA_ROOT, "pam_no_subj.npz")

OURS_PAM_REFS = {
    "PAM-NoOverlap": {
        "Ours-9D": {
            "raw1": [92.5573, 91.0305, 93.8931, 94.8473, 91.2214],
            "raw2": [92.3818, 90.9004, 93.8883, 94.8983, 91.1438],
            "sec_per_fold": 31.1,
        },
        "Ours-14D": {
            "raw1": [92.5573, 91.4122, 92.9389, 95.2290, 91.2214],
            "raw2": [92.4942, 91.3454, 92.9142, 95.2567, 90.9187],
            "sec_per_fold": 31.1,
        },
    },
    "PAM-LOSO": {
        "Ours-9D": {
            "raw1": [84.7403, 84.7701, 90.2834, 89.7898, 84.8315, 82.8402, 90.6627, 65.0838],
            "raw2": [84.3045, 83.8187, 77.9370, 89.6792, 83.9951, 81.8262, 89.4629, 58.5003],
            "sec_per_fold": 33.3,
        },
        "Ours-14D": {
            "raw1": [84.7403, 90.5172, 91.0931, 88.5886, 84.5506, 85.5030, 94.2771, 66.7598],
            "raw2": [84.4839, 89.9662, 78.0557, 88.3666, 83.6057, 84.8072, 93.5421, 62.6766],
            "sec_per_fold": 33.5,
        },
    },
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


def compute_multiclass_metrics(y_true, probs):
    p = np.nan_to_num(probs.astype(np.float64), nan=1.0 / 8.0, posinf=1.0, neginf=0.0)
    pred_cls = p.argmax(axis=-1)
    acc = accuracy_score(y_true, pred_cls) * 100.0
    macro_f1 = f1_score(y_true, pred_cls, average="macro") * 100.0
    onehot = np.eye(p.shape[1], dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((p - onehot) ** 2, axis=-1)))
    return float(acc), float(macro_f1), brier


def summarize_folds(m1_l, m2_l, br_l):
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
        "delta_acc": round(float(d1.mean()), 4),
        "pt_acc": round(float(ttest_rel(r1, a1).pvalue), 6),
        "d_acc": round(float(d1.mean() / max(d1.std(ddof=1), 1e-12)), 2),
        "delta_f1": round(float(d2.mean()), 4),
        "pt_f1": round(float(ttest_rel(r2, a2).pvalue), 6),
        "d_f1": round(float(d2.mean() / max(d2.std(ddof=1), 1e-12)), 2),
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


def resolve_pam_dir():
    for d in ("/kaggle/input/pamap2", "/kaggle/input/datasets/phamson/pamap2"):
        if os.path.isdir(d) and glob.glob(os.path.join(d, "*.dat")):
            return d
    hits = sorted(glob.glob("/kaggle/input/**/*.dat", recursive=True))
    if hits:
        return os.path.dirname(hits[0])
    raise FileNotFoundError("Could not locate PAMAP2 .dat files under /kaggle/input")


def build_pam_nooverlap():
    if os.path.exists(PAM_CACHE):
        d = np.load(PAM_CACHE)
        return d["X"], d["M"], d["T"], d["y"], d["subj"]
    pam_dir = resolve_pam_dir()
    os.makedirs(DATA_ROOT, exist_ok=True)
    cols = [4, 5, 6, 10, 11, 12, 21, 22, 23, 27, 28, 29, 38, 39, 40, 44, 45]
    keep_acts = {1: 0, 2: 1, 3: 2, 4: 3, 6: 4, 7: 5, 16: 6, 17: 7}
    dats = sorted(glob.glob(os.path.join(pam_dir, "*.dat")))[:8]
    Xs, Ms, Ts, ys, subjs = [], [], [], [], []
    for sid, dpath in enumerate(dats):
        arr = np.loadtxt(dpath)
        acts = arr[:, 1].astype(int)
        ts = arr[:, 0].astype(np.float32)
        vals = arr[:, cols].astype(np.float32)
        for i in range(0, len(arr) - 600 + 1, 600):
            u, c = np.unique(acts[i : i + 600], return_counts=True)
            maj = int(u[c.argmax()])
            if maj in keep_acts:
                xw = vals[i : i + 600]
                mw = (~np.isnan(xw)).astype(np.float32)
                xw = np.nan_to_num(xw, 0.0)
                tw = (ts[i : i + 600] - ts[i]).astype(np.float32)
                Xs.append(xw)
                Ms.append(mw)
                Ts.append(tw)
                ys.append(keep_acts[maj])
                subjs.append(sid)
    X = np.stack(Xs).astype(np.float32)
    M = np.stack(Ms).astype(np.float32)
    T = np.stack(Ts).astype(np.float32)
    y = np.array(ys, dtype=np.int64)
    subj = np.array(subjs, dtype=np.int64)
    rng = np.random.RandomState(42)
    M = M * (rng.rand(*M.shape) >= 0.6).astype(np.float32)
    X = X * M
    np.savez(PAM_CACHE, X=X, M=M, T=T, y=y, subj=subj)
    return X, M, T, y, subj


def _standardize_splits(Xtr, Mtr, Ttr, Str, ytr, Xva, Mva, Tva, Sva, yva, Xte, Mte, Tte, Ste, yte):
    obs_cnt = np.maximum(Mtr.sum(axis=(0, 1)), 1.0)
    mf = (Xtr * Mtr).sum(axis=(0, 1)) / obs_cnt
    stdf = np.sqrt((((Xtr - mf) * Mtr) ** 2).sum(axis=(0, 1)) / obs_cnt)
    stdf = np.where(stdf < 1e-6, 1.0, stdf)

    def norm(Xa, Ma, Sa):
        Xn = np.nan_to_num(np.where(Ma > 0, (Xa - mf) / stdf, 0.0).astype(np.float32), 0.0)
        return Xn, Ma, Sa

    Xtr, Mtr, Str = norm(Xtr, Mtr, Str)
    Xva, Mva, Sva = norm(Xva, Mva, Sva)
    Xte, Mte, Ste = norm(Xte, Mte, Ste)
    return (Xtr, Mtr, Ttr, Str, ytr), (Xva, Mva, Tva, Sva, yva), (Xte, Mte, Tte, Ste, yte), Xtr.shape[-1], Str.shape[-1]


def load_pam_split(ds_name, split_idx):
    X, M, T, y, subj = build_pam_nooverlap()
    S = np.zeros((len(y), 0), dtype=np.float32)
    if ds_name == "PAM-NoOverlap":
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        folds = list(skf.split(np.zeros(len(y)), y))
        trainval_idx, ite = folds[split_idx - 1]
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=42 + split_idx)
        tr_rel, va_rel = next(sss.split(np.zeros(len(trainval_idx)), y[trainval_idx]))
        itr, iva = trainval_idx[tr_rel], trainval_idx[va_rel]
        return _standardize_splits(
            X[itr], M[itr], T[itr], S[itr], y[itr],
            X[iva], M[iva], T[iva], S[iva], y[iva],
            X[ite], M[ite], T[ite], S[ite], y[ite],
        )
    if ds_name == "PAM-LOSO":
        m_te = subj == split_idx
        m_va = subj == ((split_idx + 1) % 8)
        m_tr = ~(m_te | m_va)
        return _standardize_splits(
            X[m_tr], M[m_tr], T[m_tr], S[m_tr], y[m_tr],
            X[m_va], M[m_va], T[m_va], S[m_va], y[m_va],
            X[m_te], M[m_te], T[m_te], S[m_te], y[m_te],
        )
    raise ValueError(ds_name)


def layer_of_patches(n_patch):
    if n_patch <= 1:
        return 1
    if n_patch % 2 == 0:
        return 1 + layer_of_patches(n_patch // 2)
    return layer_of_patches(n_patch + 1)


def build_official_hipatch_pam(d_inp, n_classes, device, npatch=64):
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

    args = SimpleNamespace(
        dataset="PAM",
        ndim=d_inp,
        d_static=0,
        n_class=n_classes,
        history=600,
        patch_size=600.0 / float(npatch),
        stride=600.0 / float(npatch),
        npatch=npatch,
        patch_layer=layer_of_patches(npatch),
        scale_patch_size=1.0 / float(npatch),
        hid_dim=64,
        nhead=1,
        nlayer=1,
        alpha=1.0,
        res=1.0,
        task="classification",
        device=device,
    )
    return Hi_Patch(args).to(device)


def pack_hipatch_batch(xb, mb, tb, t_max, npatch=64):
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


def run_hipatch_pam_fold(ds_name, fold_label, seed, tr, va, te, di, device, epochs=25, target_bs=32, init_bs=8, lr=1e-3, log_prefix="[GPU]"):
    seed_everything(seed)
    t_max = max(float(tr[2].max()), 1.0)
    tr_ds = TensorDataset(*[torch.from_numpy(a) for a in tr])
    va_ds = TensorDataset(*[torch.from_numpy(a) for a in va])
    te_ds = TensorDataset(*[torch.from_numpy(a) for a in te])

    def _run_with_bs(eff_bs):
        accum = max(1, target_bs // eff_bs)
        mdl = build_official_hipatch_pam(di, 8, device)
        n_params = count_params(mdl)
        tr_ld = DataLoader(tr_ds, batch_size=eff_bs, shuffle=True)
        va_ld = DataLoader(va_ds, batch_size=eff_bs, shuffle=False)
        te_ld = DataLoader(te_ds, batch_size=eff_bs, shuffle=False)
        opt = torch.optim.Adam(mdl.parameters(), lr=lr)
        crit = nn.CrossEntropyLoss()

        def _eval(ld):
            mdl.eval()
            ps, ys = [], []
            with torch.no_grad():
                for xb, mb, tb, sb, yb in ld:
                    xp, tp, mp = pack_hipatch_batch(xb.to(device), mb.to(device), tb.to(device), t_max)
                    logits = mdl.classification(xp, tp, mp, P_static=None)
                    ps.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
                    ys.append(yb.numpy())
            return np.concatenate(ps, axis=0), np.concatenate(ys, axis=0)

        best_v, best_st = -1.0, None
        t0 = time.time()
        for ep in range(1, epochs + 1):
            ep_t0 = time.time()
            mdl.train()
            opt.zero_grad(set_to_none=True)
            for bi, (xb, mb, tb, sb, yb) in enumerate(tr_ld):
                xp, tp, mp = pack_hipatch_batch(xb.to(device), mb.to(device), tb.to(device), t_max)
                logits = mdl.classification(xp, tp, mp, P_static=None)
                loss = crit(logits, yb.long().to(device)) / float(accum)
                loss.backward()
                if (bi + 1) % accum == 0 or (bi + 1) == len(tr_ld):
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            pv, yv = _eval(va_ld)
            v1 = accuracy_score(yv, pv.argmax(axis=-1)) * 100.0
            if v1 > best_v:
                best_v = v1
                best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            if ep in (1, 13, 25):
                print(f"{log_prefix} [Hi-Patch-Official {ds_name} F{fold_label} ep {ep:2d}/25] ValAcc={v1:.2f}% ({time.time() - ep_t0:.1f}s)", flush=True)
        mdl.load_state_dict(best_st)
        pte, yte = _eval(te_ld)
        acc, mf1, br = compute_multiclass_metrics(yte, pte)
        return {
            "fold": fold_label, "seed": seed, "val_acc": round(best_v, 4),
            "acc": round(acc, 4), "macro_f1": round(mf1, 4), "brier": round(br, 5),
            "sec": round(time.time() - t0, 1), "eff_bs": eff_bs, "params": n_params,
        }, pte

    for cur_bs in (init_bs, 4, 2):
        try:
            return _run_with_bs(cur_bs)
        except torch.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            print(f"{log_prefix} [WARN] Hi-Patch CUDA OOM at bs={cur_bs}; retrying smaller bs", flush=True)
            if cur_bs == 2:
                raise


def _exec_tasks(gpu_idx, tasks, out_json, oof_npz):
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_idx)
        dev = torch.device(f"cuda:{gpu_idx}")
    else:
        dev = torch.device("cpu")
    res = {"gpu": gpu_idx, "datasets": {"PAM-NoOverlap": [], "PAM-LOSO": []}, "errors": {}}
    oofs = {}
    for ds_name, f_label, sp_idx, seed in tasks:
        try:
            tr, va, te, di, _ = load_pam_split(ds_name, sp_idx)
            rec, probs = run_hipatch_pam_fold(ds_name, f_label, seed, tr, va, te, di, dev, log_prefix=f"[GPU{gpu_idx}]")
            res["datasets"][ds_name].append(rec)
            oofs[f"HiPatch_{ds_name}_f{f_label}"] = probs
            print(f"[GPU{gpu_idx}] [Hi-Patch-Official | {ds_name} F{f_label}] Acc={rec['acc']:.2f}% MacroF1={rec['macro_f1']:.2f}% ({rec['sec']:.1f}s)", flush=True)
        except Exception:
            res["errors"][f"{ds_name}_f{f_label}"] = traceback.format_exc()
            print(f"[GPU{gpu_idx}] ERR {ds_name} F{f_label}:\n{res['errors'][f'{ds_name}_f{f_label}']}", flush=True)
        save_json(out_json, res)
        if oofs:
            np.savez_compressed(oof_npz, **oofs)


def main():
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)]
    pkgs = ensure_packages()
    sha = clone_repo("https://github.com/qianlima-lab/Hi-Patch.git", os.path.join(REPO_ROOT, "Hi-Patch"))
    print(f"[*] Wave 3B: Official Hi-Patch PAM | GPUs={n_gpus} {gpu_names} | Hi-Patch SHA={sha} | pkgs={pkgs}", flush=True)

    tr1, _, _, di1, _ = load_pam_split("PAM-NoOverlap", 1)
    dev0 = torch.device("cuda:0" if n_gpus > 0 else "cpu")
    t_max1 = max(float(tr1[2].max()), 1.0)
    m_smk = build_official_hipatch_pam(di1, 8, dev0)
    if dev0.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev0)
    for bsz in (8, 1):
        xp0, tp0, mp0 = pack_hipatch_batch(
            torch.from_numpy(tr1[0][:bsz]).to(dev0),
            torch.from_numpy(tr1[1][:bsz]).to(dev0),
            torch.from_numpy(tr1[2][:bsz]).to(dev0),
            t_max1,
        )
        out_smk = m_smk.classification(xp0, tp0, mp0, P_static=None)
        out_smk.sum().backward()
        assert out_smk.shape == (bsz, 8), f"Unexpected shape: {out_smk.shape}"
        del out_smk, xp0, tp0, mp0
    peak_gb = torch.cuda.max_memory_allocated(dev0) / (1024 ** 3) if dev0.type == "cuda" else 0.0
    smk_params = count_params(m_smk)
    print(f"[*] Hi-Patch PAM smoke OK (npatch=64, B=8 & B=1): params={smk_params:,d}, peak_vram={peak_gb:.2f} GiB", flush=True)
    del m_smk
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gpu0_tasks = [("PAM-NoOverlap", f, f, 42 + f) for f in range(1, 6)] + [("PAM-LOSO", 0, 0, 43), ("PAM-LOSO", 1, 1, 44)]
    gpu1_tasks = [("PAM-LOSO", f, f, 42 + f + 1) for f in range(2, 8)]

    out0, out1 = os.path.join(OUT_DIR, "pam_hp_gpu0.json"), os.path.join(OUT_DIR, "pam_hp_gpu1.json")
    oof0, oof1 = os.path.join(OUT_DIR, "pam_hp_oof_gpu0.npz"), os.path.join(OUT_DIR, "pam_hp_oof_gpu1.npz")

    if n_gpus >= 2:
        ctx = mp.get_context("spawn")
        p0 = ctx.Process(target=_exec_tasks, args=(0, gpu0_tasks, out0, oof0))
        p1 = ctx.Process(target=_exec_tasks, args=(1, gpu1_tasks, out1, oof1))
        p0.start()
        p1.start()
        p0.join()
        p1.join()
    else:
        _exec_tasks(0, gpu0_tasks + gpu1_tasks, out0, oof0)

    merged = {"PAM-NoOverlap": [], "PAM-LOSO": []}
    errors = {}
    for p in (out0, out1):
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            for ds_n, lst in d.get("datasets", {}).items():
                merged[ds_n].extend(lst)
            errors.update(d.get("errors", {}))

    ds_summary = {}
    for ds_n in ("PAM-NoOverlap", "PAM-LOSO"):
        lst = sorted(merged[ds_n], key=lambda r: r["fold"])
        if not lst:
            continue
        m1_l = [r["acc"] for r in lst]
        m2_l = [r["macro_f1"] for r in lst]
        br_l = [r["brier"] for r in lst]
        t_l = [r["sec"] for r in lst]
        s = summarize_folds(m1_l, m2_l, br_l)
        s["params"] = lst[0]["params"]
        s["sec_per_fold"] = round(float(np.mean(t_l)), 1)
        s["folds"] = lst
        s["vs_ours9d"] = paired_compare("Ours-9D", OURS_PAM_REFS[ds_n]["Ours-9D"]["raw1"], OURS_PAM_REFS[ds_n]["Ours-9D"]["raw2"], m1_l, m2_l)
        s["vs_ours14d"] = paired_compare("Ours-14D", OURS_PAM_REFS[ds_n]["Ours-14D"]["raw1"], OURS_PAM_REFS[ds_n]["Ours-14D"]["raw2"], m1_l, m2_l)
        ds_summary[ds_n] = {"Hi-Patch-Official": s}

    all_oofs = {}
    for op in (oof0, oof1):
        if os.path.exists(op):
            with np.load(op) as z:
                for kf in z.files:
                    all_oofs[kf] = z[kf]
    if all_oofs:
        np.savez_compressed(OOF_PATH, **all_oofs)

    summary = {
        "datasets": ds_summary,
        "elapsed_min": round(elapsed_min(), 2),
        "n_gpus": n_gpus,
        "gpu_names": gpu_names,
        "torch_version": torch.__version__,
        "packages": pkgs,
        "repo_shas": {"Hi-Patch": sha},
        "references": OURS_PAM_REFS,
        "errors": errors,
    }
    save_json(SUMMARY_PATH, summary)
    for ds_n, dd in ds_summary.items():
        s = dd["Hi-Patch-Official"]
        print(
            f"--> [Wave 3B Hi-Patch | {ds_n}] folds={s['n_folds']} | "
            f"Acc={s['m1']:.2f}±{s['s1']:.2f} | MacroF1={s['m2']:.2f}±{s['s2']:.2f} | {s['sec_per_fold']:.1f}s/fold",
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
        SUMMARY_PATH = os.path.join(OUT_DIR, "official_pam_hipatch_results.json")
        OOF_PATH = os.path.join(OUT_DIR, "official_pam_hipatch_oof.npz")
    if args.repo_root:
        REPO_ROOT = args.repo_root
        os.environ["IMTS_REPO_ROOT"] = REPO_ROOT
    if args.data_root:
        DATA_ROOT = args.data_root
        PAM_CACHE = os.path.join(DATA_ROOT, "pam_no_subj.npz")
        os.environ["IMTS_DATA_ROOT"] = DATA_ROOT
    os.makedirs(OUT_DIR, exist_ok=True)
    main()
