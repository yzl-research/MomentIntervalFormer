"""Shared training, validation-first checkpointing, and statistical testing helpers."""

import json
import math
import os
import time

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .stats import holm_bonferroni, nadeau_bengio_corrected_t, paired_test_summary, summarize_folds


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
    """Evaluate model probabilities and primary discrimination metrics on a DataLoader."""
    model.eval()
    preds, ys = [], []
    use_amp = device.type == "cuda"
    amp_dev = "cuda" if use_amp else "cpu"
    with torch.no_grad():
        for xb, mb, tb, sb, yb in loader:
            xb, mb, tb, sb = xb.to(device), mb.to(device), tb.to(device), sb.to(device)
            with torch.amp.autocast(amp_dev, dtype=torch.float16, enabled=use_amp):
                logits = model(xb, mb, tb, sb)  # (B,) binary or (B, num_classes)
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
        # Select checkpoint strictly by validation metric (AUROC on P12/P19, Acc on PAM)
        v1, _, _, _ = eval_preds(model, va_ld, device, num_classes)
        if v1 > best_v:
            best_v = v1
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st)
    t1, t2, p_te, y_te = eval_preds(model, te_ld, device, num_classes)
    return best_v, t1, t2, time.time() - t0, p_te, y_te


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
