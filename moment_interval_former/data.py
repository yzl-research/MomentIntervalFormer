"""Dataset preparation, leakage-free train-only standardization, and perturbations."""

import glob
import os
import subprocess
import zipfile

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


def ensure_p12(root="./data"):
    """Ensure preprocessed P12 data from Raindrop P12data scripts exist under root."""
    repo_dir = os.path.join(root, "Raindrop")
    if not os.path.exists(repo_dir):
        os.makedirs(root, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/mims-harvard/Raindrop.git", repo_dir], check=True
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
        subprocess.run(["python", "ParseData.py"], cwd=ps_dir, check=True)
        subprocess.run(["python", "IrregularSampling.py"], cwd=ps_dir, check=False)
        subprocess.run(["python", "remove_outliers.py"], cwd=ps_dir, check=True)
    return dpath


def get_p12_channel_names(root="./data"):
    """Return P12 dynamic channel names matching processed ts_params order."""
    p_file = os.path.join(root, "Raindrop", "P12data", "processed_data", "ts_params.npy")
    if os.path.exists(p_file):
        return [str(v) for v in np.load(p_file, allow_pickle=True)]
    return [f"Ch_{i}" for i in range(36)]


def build_p12_disjoint_cache(root="./data"):
    """Build or load cached full P12 tensors (N=11,988) for patient-disjoint CV."""
    cache = os.path.join(root, "p12_all_cache.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["X"], d["M"], d["T"], d["S"], d["y"]
    base = ensure_p12(root)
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
    os.makedirs(root, exist_ok=True)
    np.savez(cache, X=x_arr, M=m_arr, T=t_arr, S=s_arr, y=y)
    return x_arr, m_arr, t_arr, s_arr, y


def build_p19_cache(csv_path="./data/p19/Dataset.csv", cache="./data/p19_cache.npz"):
    """Build or load cached P19 stays filtered to 2 <= L <= 59 hours."""
    if os.path.exists(cache):
        d = np.load(cache)
        return d["X"], d["M"], d["T"], d["S"], d["y"]
    import pandas as pd

    os.makedirs(os.path.dirname(cache), exist_ok=True)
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


def discover_pam_dats(pam_dir="./data/pamap2"):
    """Locate the 8 PAMAP2 subject Protocol .dat files."""
    if pam_dir and os.path.isdir(pam_dir):
        cands = sorted(glob.glob(os.path.join(pam_dir, "**", "*.dat"), recursive=True))
        proto = [p for p in cands if "optional" not in p.lower()]
        pick = proto if len(proto) >= 8 else cands
        if len(pick) >= 8:
            return pick[:8]
    return []


def build_pam_nooverlap(pam_dir="./data/pamap2", cache=None, mask_seed=42, data_root="./data"):
    """Build non-overlapping 6s PAMAP2 windows (T=600) with uniform 60% observation masking."""
    if cache is None:
        suffix = "" if mask_seed == 42 else f"_s{mask_seed}"
        cache = os.path.join(data_root, f"pam_no_subj{suffix}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["X"], d["M"], d["T"], d["y"], d["subj"]
    dats = discover_pam_dats(pam_dir)
    if len(dats) < 8:
        raise FileNotFoundError(f"Expected 8 PAMAP2 .dat files under {pam_dir}")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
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
    """Standardize dynamic and static features strictly from training-fold observed statistics."""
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
    """Return disjoint train, validation, and test indices for 1-based fold index."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(y)), y))
    trainval_idx, ite = folds[split_idx_1based - 1]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=42 + split_idx_1based)
    tr_rel, va_rel = next(sss.split(np.zeros(len(trainval_idx)), y[trainval_idx]))
    return trainval_idx[tr_rel], trainval_idx[va_rel], ite


def get_fold_tensors(cache_data, fold_1idx):
    """Slice a cached 5-tuple dataset by disjoint fold index and standardize on train split."""
    x, m, t, s, y = cache_data
    itr, iva, ite = disjoint_5fold_indices(y, fold_1idx)
    return standardize_splits(
        x[itr], m[itr], t[itr], s[itr], y[itr],
        x[iva], m[iva], t[iva], s[iva], y[iva],
        x[ite], m[ite], t[ite], s[ite], y[ite],
    )


def load_p12_official(split_idx, data_root="./data"):
    """Load one official P12 80/10/10 split with fold-internal standardization."""
    base = ensure_p12(data_root)
    pdict = np.load(os.path.join(base, "processed_data", "PTdict_list.npy"), allow_pickle=True)
    outcomes = np.load(os.path.join(base, "processed_data", "arr_outcomes.npy"), allow_pickle=True)
    idx_tr, idx_va, idx_te = np.load(os.path.join(base, "splits", f"phy12_split{split_idx}.npy"), allow_pickle=True)
    y_all = outcomes[:, -1].astype(np.int64) if outcomes.ndim == 2 else outcomes.astype(np.int64)
    t_len, f_dim = pdict[0]["arr"].shape
    d_stat = len(pdict[0]["extended_static"])

    def _ext(idxs):
        x_a = np.zeros((len(idxs), t_len, f_dim), dtype=np.float32)
        t_a = np.zeros((len(idxs), t_len), dtype=np.float32)
        s_a = np.zeros((len(idxs), d_stat), dtype=np.float32)
        for k, idx in enumerate(idxs):
            rec = pdict[idx]
            x_a[k] = rec["arr"]
            t_a[k] = np.asarray(rec["time"], dtype=np.float32).reshape(-1)[:t_len]
            s_a[k] = rec["extended_static"]
        return x_a, (x_a != 0.0).astype(np.float32), t_a, s_a, y_all[idxs]

    return standardize_splits(*_ext(idx_tr), *_ext(idx_va), *_ext(idx_te))


def load_p12_disjoint(fold_1based, data_root="./data"):
    """Load one patient-disjoint P12 5-fold CV split."""
    return get_fold_tensors(build_p12_disjoint_cache(data_root), fold_1based)


def load_split(name, split_idx, data_root="./data"):
    """Load a split across P12 (official), P19, PAM-NoOverlap, and PAM-LOSO."""
    if name == "P12":
        return load_p12_official(split_idx, data_root=data_root)
    if name == "P19":
        x, m, t, s, y = build_p19_cache(
            csv_path=os.path.join(data_root, "p19", "Dataset.csv"),
            cache=os.path.join(data_root, "p19_cache.npz"),
        )
        itr, iva, ite = disjoint_5fold_indices(y, split_idx)
        return standardize_splits(
            x[itr], m[itr], t[itr], s[itr], y[itr],
            x[iva], m[iva], t[iva], s[iva], y[iva],
            x[ite], m[ite], t[ite], s[ite], y[ite],
        )
    if name == "PAM-NoOverlap":
        x, m, t, y, _ = build_pam_nooverlap(
            pam_dir=os.path.join(data_root, "pamap2"),
            cache=os.path.join(data_root, "pam_no_subj.npz"),
            mask_seed=42,
            data_root=data_root,
        )
        s = np.zeros((len(y), 0), dtype=np.float32)
        itr, iva, ite = disjoint_5fold_indices(y, split_idx)
        return standardize_splits(
            x[itr], m[itr], t[itr], s[itr], y[itr],
            x[iva], m[iva], t[iva], s[iva], y[iva],
            x[ite], m[ite], t[ite], s[ite], y[ite],
        )
    if name == "PAM-LOSO":
        x, m, t, y, subj = build_pam_nooverlap(
            pam_dir=os.path.join(data_root, "pamap2"),
            cache=os.path.join(data_root, "pam_no_subj.npz"),
            mask_seed=42,
            data_root=data_root,
        )
        s = np.zeros((len(y), 0), dtype=np.float32)
        m_te = subj == split_idx
        m_va = subj == ((split_idx + 1) % 8)
        m_tr = ~(m_te | m_va)
        return standardize_splits(
            x[m_tr], m[m_tr], t[m_tr], s[m_tr], y[m_tr],
            x[m_va], m[m_va], t[m_va], s[m_va], y[m_va],
            x[m_te], m[m_te], t[m_te], s[m_te], y[m_te],
        )
    raise ValueError(f"Unknown dataset name: {name}")


def drop_sensors_exact(x, m, drop_ratio, seed):
    """Deterministically drop channels without replacement for robustness evaluation."""
    rng = np.random.RandomState(seed)
    n_samples, _, c_dim = x.shape
    n_drop = max(1, int(round(c_dim * drop_ratio)))
    xd, md = x.copy(), m.copy()
    for i in range(n_samples):
        ch = rng.choice(c_dim, size=n_drop, replace=False)
        xd[i, :, ch] = 0.0
        md[i, :, ch] = 0.0
    return xd, md


def permute_dt_schedule(x, m, t, seed=42):
    """Permute valid step positions per sample while preserving channel observation counts."""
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


def apply_markov_bursty_mask(m_orig, t_grid, seed=42, target_missing=0.60, p_stay_off=0.92):
    """Apply a two-state Markov bursty observation mask yielding bursty intervals."""
    rng = np.random.RandomState(seed)
    bsz, t_len, c_dim = m_orig.shape
    p_obs = 1.0 - target_missing
    p_off_to_on = 1.0 - p_stay_off
    p_on_to_off = float(np.clip(p_off_to_on * (target_missing / max(p_obs, 1e-4)), 0.01, 0.95))
    p_stay_on = 1.0 - p_on_to_off

    burst_mask = np.zeros_like(m_orig, dtype=np.float32)
    state = rng.rand(bsz, c_dim) < p_obs
    u = rng.rand(bsz, t_len, c_dim)
    for step in range(t_len):
        burst_mask[:, step, :] = state.astype(np.float32)
        stay = np.where(state, p_stay_on, p_stay_off)
        flip = u[:, step, :] > stay
        state = np.where(flip, ~state, state)
    out_m = m_orig * burst_mask

    b_vals = []
    for i in range(min(bsz, 200)):
        for c in range(c_dim):
            ts = t_grid[i, out_m[i, :, c] > 0.5]
            if len(ts) >= 3:
                dt = np.diff(ts)
                mu, sd = dt.mean(), dt.std()
                b_vals.append((sd - mu) / (sd + mu + 1e-6))
    mean_bc = float(np.mean(b_vals)) if b_vals else 0.0
    return out_m, mean_bc


def load_pam_bursty(pam_dats, seed=42):
    """Build non-overlapping 6s PAMAP2 windows under a Markov bursty missingness mask."""
    cols = [4, 5, 6, 10, 11, 12, 21, 22, 23, 27, 28, 29, 38, 39, 40, 44, 45]
    keep_acts = {1: 0, 2: 1, 3: 2, 4: 3, 6: 4, 7: 5, 16: 6, 17: 7}
    xs, ms, ts_l, ys = [], [], [], []
    for dfile in pam_dats[:8]:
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
    x_arr = np.stack(xs).astype(np.float32)
    m_raw = np.stack(ms).astype(np.float32)
    t_arr = np.stack(ts_l).astype(np.float32)
    y_arr = np.array(ys, dtype=np.int64)
    m_burst, mean_bc = apply_markov_bursty_mask(m_raw, t_arr, seed=seed, target_missing=0.60)
    return x_arr * m_burst, m_burst, t_arr, y_arr, mean_bc
