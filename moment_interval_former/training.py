"""Shared training, validation-first checkpointing, and statistical testing helpers."""

import json
import math
import os
import time

import numpy as np
from scipy.stats import t as t_dist
from scipy.stats import ttest_rel
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_json(path, default_obj=None):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {} if default_obj is None else default_obj


def save_json(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def eval_preds(model, loader, device, num_classes=1):
    model.eval()
    preds, ys = [], []
    use_amp = device.type == "cuda"
    amp_dev = "cuda" if use_amp else "cpu"
    with torch.no_grad():
        for xb, mb, tb, sb, yb in loader:
            xb, mb, tb, sb = xb.to(device), mb.to(device), tb.to(device), sb.to(device)
            with torch.amp.autocast(amp_dev, dtype=torch.float16, enabled=use_amp):
                logits = model(xb, mb, tb, sb)
            if num_classes == 1:
                preds.append(torch.sigmoid(logits.float()).cpu().numpy())
            else:
                preds.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
            ys.append(yb.numpy())
    p = np.concatenate(preds, axis=0)
    y = np.concatenate(ys, axis=0)
    if num_classes == 1:
        return roc_auc_score(y, p) * 100.0, average_precision_score(y, p) * 100.0, p, y
    pred_cls = p.argmax(axis=-1)
    return accuracy_score(y, pred_cls) * 100.0, f1_score(y, pred_cls, average="macro") * 100.0, pred_cls, y


def train_one_fold(model, tr, va, te, device, num_classes=1, epochs=20, bs=128, lr=1e-3):
    """Per-epoch cosine annealing + gradient clipping (1.0) matching main benchmark tables."""
    ytr = tr[4]
    tr_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in tr]), batch_size=bs, shuffle=True)
    va_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in va]), batch_size=bs * 2, shuffle=False)
    te_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in te]), batch_size=bs * 2, shuffle=False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    if num_classes == 1:
        pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
        crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))
    else:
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
        v1, _, _, _ = eval_preds(model, va_ld, device, num_classes)
        if v1 > best_v:
            best_v = v1
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st)
    t1, t2, p_te, y_te = eval_preds(model, te_ld, device, num_classes)
    return best_v, t1, t2, time.time() - t0, p_te, y_te


def train_eval_fold_per_batch(
    model_fn,
    tr_tuple,
    va_tuple,
    te_tuple,
    num_classes=1,
    batch_size=128,
    epochs=20,
    lr=1e-3,
    accum_steps=1,
    seed=42,
    device=None,
    measure_unobs_mass=False,
):
    """Legacy per-batch cosine annealing training loop without gradient clipping (internal reference only)."""
    seed_everything(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_fn().to(device)
    n_params = sum(p.numel() for p in model.parameters())

    xtr, mtr, ttr, str_, ytr = tr_tuple
    xva, mva, tva, sva, yva = va_tuple
    xte, mte, tte, ste, yte = te_tuple

    ds_tr = TensorDataset(
        torch.from_numpy(xtr), torch.from_numpy(mtr), torch.from_numpy(ttr), torch.from_numpy(str_), torch.from_numpy(ytr)
    )
    ds_va = TensorDataset(
        torch.from_numpy(xva), torch.from_numpy(mva), torch.from_numpy(tva), torch.from_numpy(sva), torch.from_numpy(yva)
    )
    ds_te = TensorDataset(
        torch.from_numpy(xte), torch.from_numpy(mte), torch.from_numpy(tte), torch.from_numpy(ste), torch.from_numpy(yte)
    )

    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)
    dl_va = DataLoader(ds_va, batch_size=max(batch_size * 2, 128), shuffle=False)
    dl_te = DataLoader(ds_te, batch_size=max(batch_size * 2, 128), shuffle=False)

    if num_classes == 1:
        pos = max(float((ytr == 1).sum()), 1.0)
        neg = max(float((ytr == 0).sum()), 1.0)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], device=device))
    else:
        criterion = nn.CrossEntropyLoss()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    steps_per_epoch = max(math.ceil(len(dl_tr) / max(accum_steps, 1)), 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs * steps_per_epoch, 1), eta_min=1e-5)
    use_amp = device.type == "cuda"
    amp_dev = "cuda" if use_amp else "cpu"
    scaler = torch.amp.GradScaler(amp_dev, enabled=use_amp)

    best_va, best_state = -1.0, None
    t0 = time.perf_counter()
    total_opt_steps = 0

    def _predict(dl, collect_unobs=False):
        model.eval()
        preds, targets, umass = [], [], []
        with torch.no_grad():
            for xb, mb, tb, sb, yb in dl:
                xb, mb, tb, sb = xb.to(device), mb.to(device), tb.to(device), sb.to(device)
                with torch.amp.autocast(amp_dev, enabled=use_amp):
                    if collect_unobs and hasattr(model, "mask_unobs_attn"):
                        logits, um = model(xb, mb, tb, sb, return_unobs_mass=True)
                        if um is not None:
                            umass.append(um.cpu().numpy())
                    else:
                        logits = model(xb, mb, tb, sb)
                if num_classes == 1:
                    preds.append(torch.sigmoid(logits.float()).cpu().numpy())
                else:
                    preds.append(logits.float().argmax(dim=-1).cpu().numpy())
                targets.append(yb.numpy())
        pr = np.concatenate(preds)
        tg = np.concatenate(targets)
        if num_classes == 1:
            m1 = roc_auc_score(tg, pr) * 100.0
            m2 = average_precision_score(tg, pr) * 100.0
        else:
            m1 = accuracy_score(tg, pr) * 100.0
            m2 = f1_score(tg, pr, average="macro") * 100.0
        extra = float(np.concatenate(umass).mean()) if umass else None
        return m1, m2, extra

    for _ in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        for bi, (xb, mb, tb, sb, yb) in enumerate(dl_tr):
            xb, mb, tb, sb, yb = xb.to(device), mb.to(device), tb.to(device), sb.to(device), yb.to(device)
            with torch.amp.autocast(amp_dev, enabled=use_amp):
                logits = model(xb, mb, tb, sb)
                loss = criterion(logits, yb.float() if num_classes == 1 else yb) / accum_steps
            scaler.scale(loss).backward()
            if ((bi + 1) % accum_steps == 0) or ((bi + 1) == len(dl_tr)):
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                total_opt_steps += 1
        va1, _, _ = _predict(dl_va)
        if va1 > best_va:
            best_va = va1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    te1, te2, unobs_m = _predict(dl_te, collect_unobs=measure_unobs_mass)
    info = {
        "m1": float(te1),
        "m2": float(te2),
        "params": int(n_params),
        "elapsed_s": round(elapsed, 2),
        "sec_per_epoch": round(elapsed / max(epochs, 1), 3),
        "ms_per_step": round(elapsed * 1000.0 / max(total_opt_steps, 1), 2),
        "opt_steps": int(total_opt_steps),
    }
    if unobs_m is not None:
        info["unobs_attn_mass"] = round(unobs_m * 100.0, 2)
    return info, model


def holm_bonferroni(pvals):
    """Return Holm-Bonferroni adjusted p-values preserving original list order."""
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adj[orig_i] = round(running_max, 6)
    return adj


def summarize_folds(vals_a, vals_b=None, name_a="AUROC", name_b="AUPRC"):
    """Compute sample mean, ddof=1 standard deviation, and 95% t-distribution CI."""
    arr_a = np.asarray(vals_a, dtype=np.float64)
    n = len(arr_a)
    m_a = float(arr_a.mean())
    s_a = float(arr_a.std(ddof=1)) if n > 1 else 0.0
    tcrit = float(t_dist.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    half_a = tcrit * s_a / math.sqrt(max(n, 1)) if n > 1 else 0.0
    out = {
        "raw1": [round(float(v), 4) for v in arr_a],
        "m1": round(m_a, 2),
        "s1": round(s_a, 2),
        "ci1": [round(m_a - half_a, 2), round(m_a + half_a, 2)],
        "metric1": name_a,
    }
    if vals_b is not None:
        arr_b = np.asarray(vals_b, dtype=np.float64)
        m_b = float(arr_b.mean())
        s_b = float(arr_b.std(ddof=1)) if n > 1 else 0.0
        half_b = tcrit * s_b / math.sqrt(max(n, 1)) if n > 1 else 0.0
        out.update(
            {
                "raw2": [round(float(v), 4) for v in arr_b],
                "m2": round(m_b, 2),
                "s2": round(s_b, 2),
                "ci2": [round(m_b - half_b, 2), round(m_b + half_b, 2)],
                "metric2": name_b,
            }
        )
    return out


def paired_test_summary(cand_raw, ref_raw):
    """Two-sided paired t-test and paired Cohen's d (ddof=1)."""
    a = np.asarray(cand_raw, dtype=np.float64)
    b = np.asarray(ref_raw, dtype=np.float64)
    diff = b - a
    sd = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
    d_val = float(diff.mean() / sd) if sd > 1e-12 else 0.0
    _, p_val = ttest_rel(b, a)
    return {"p_t": round(float(p_val), 6), "cohen_d": round(d_val, 2)}


def paired_bootstrap_pvalue(y, p_ours, p_base, num_classes=1, n_boot=2000, seed=42, clusters=None):
    """Two-sided paired out-of-fold bootstrap comparison (cluster-level when clusters is given)."""
    rng = np.random.RandomState(seed)
    n = len(y)
    diffs_1, diffs_2 = [], []
    if clusters is not None:
        uniq_c = np.unique(clusters)
        c_idx = [np.where(clusters == c)[0] for c in uniq_c]
        k_c = len(c_idx)
        for _ in range(n_boot):
            chosen = rng.randint(0, k_c, size=k_c)
            idx = np.concatenate([c_idx[c] for c in chosen])
            yb, po, pb = y[idx], p_ours[idx], p_base[idx]
            diffs_1.append(accuracy_score(yb, po) - accuracy_score(yb, pb))
            diffs_2.append(f1_score(yb, po, average="macro") - f1_score(yb, pb, average="macro"))
    else:
        for _ in range(n_boot):
            idx = rng.randint(0, n, size=n)
            yb, po, pb = y[idx], p_ours[idx], p_base[idx]
            if num_classes == 1:
                if yb.min() == yb.max():
                    continue
                diffs_1.append(roc_auc_score(yb, po) - roc_auc_score(yb, pb))
                diffs_2.append(average_precision_score(yb, po) - average_precision_score(yb, pb))
            else:
                diffs_1.append(accuracy_score(yb, po) - accuracy_score(yb, pb))
                diffs_2.append(f1_score(yb, po, average="macro") - f1_score(yb, pb, average="macro"))
    d1, d2 = np.array(diffs_1), np.array(diffs_2)
    p1 = 2.0 * min((d1 <= 0).mean(), (d1 >= 0).mean())
    p2 = 2.0 * min((d2 <= 0).mean(), (d2 >= 0).mean())
    return float(p1), float(p2)
