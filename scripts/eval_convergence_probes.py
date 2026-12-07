#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convergence and Reference-Query Diagnostics for mTAND, Warpformer, and Ours-9D.

Evaluates:
  1. mTAND+Static on P19-Disjoint Fold 1 across 20 vs. 50 epochs, 60 reference
     queries (matching T=60), and unweighted cross-entropy.
  2. 50-epoch P12-Disjoint convergence trajectories for Ours-9D (all 5 folds),
     mTAND+Static (Fold 1), and Warpformer+Static (Fold 1).
"""

import argparse
import multiprocessing as mp
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT_DIR not in sys.path:
    sys.path.insert(0, REPO_ROOT_DIR)

from moment_interval_former.data import (  # noqa: E402
    build_p12_disjoint_cache,
    build_p19_cache,
    get_fold_tensors,
    standardize_splits,
)
from moment_interval_former.model import MomentIntervalFormer  # noqa: E402
from moment_interval_former.training import save_json, seed_everything  # noqa: E402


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


def build_official_mtan(d_inp, d_stat, t_scale, device, repo_root, n_query=128):
    mtan_src = os.path.join(repo_root, "mTAN", "src")
    if mtan_src not in sys.path:
        sys.path.insert(0, mtan_src)
    from models import enc_mtan_classif

    query = torch.linspace(0.0, 1.0, n_query)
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

    class MTANWithStatic(nn.Module):
        def __init__(self, encoder, d_s, t_sc, nhid=128, dropout=0.2):
            super().__init__()
            self.encoder = encoder
            self.t_scale = float(max(t_sc, 1.0))
            self.has_stat = d_s > 0
            self.stat_proj = (
                nn.Sequential(nn.Linear(d_s, 32), nn.GELU(), nn.Dropout(dropout))
                if self.has_stat
                else None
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

    return MTANWithStatic(core, d_stat, t_scale).to(device)


def run_mtan_probe(tr, va, te, di, ds, t_scale, device, repo_root, tag, epochs=20, bs=128, lr=1e-3, n_query=128, weighted=True, seed=43):
    seed_everything(seed)
    tr_ds = TensorDataset(*[torch.from_numpy(a) for a in tr])
    va_ds = TensorDataset(*[torch.from_numpy(a) for a in va])
    te_ds = TensorDataset(*[torch.from_numpy(a) for a in te])
    mdl = build_official_mtan(di, ds, t_scale, device, repo_root, n_query=n_query)
    tr_ld = DataLoader(tr_ds, batch_size=bs, shuffle=True)
    va_ld = DataLoader(va_ds, batch_size=max(bs * 2, 128), shuffle=False)
    te_ld = DataLoader(te_ds, batch_size=max(bs * 2, 128), shuffle=False)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    ytr = tr[4]
    pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0) if weighted else 1.0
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
    milestones = {}
    t0 = time.time()
    for ep in range(1, epochs + 1):
        mdl.train()
        for xb, mb, tb, sb, yb in tr_ld:
            opt.zero_grad(set_to_none=True)
            logits = mdl(xb.to(device), mb.to(device), tb.to(device), sb.to(device))
            loss = crit(logits, yb.long().to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
        sched.step()
        pv, yv = _eval(va_ld)
        v1 = roc_auc_score(yv, pv) * 100.0
        if v1 > best_v:
            best_v = v1
            best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        if ep in (10, 20, 30, 40, 50) or ep == epochs:
            cur_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            mdl.load_state_dict(best_st)
            pt, yt = _eval(te_ld)
            milestones[f"ep{ep}"] = {
                "best_val_auroc": round(best_v, 4),
                "test_auroc": round(roc_auc_score(yt, pt) * 100.0, 4),
                "test_auprc": round(average_precision_score(yt, pt) * 100.0, 4),
                "sec": round(time.time() - t0, 1),
            }
            mdl.load_state_dict(cur_st)
            print(f"[{tag} ep={ep}/{epochs}] best_val={best_v:.2f}% test={milestones[f'ep{ep}']['test_auroc']:.2f}/{milestones[f'ep{ep}']['test_auprc']:.2f} ({time.time()-t0:.1f}s)", flush=True)
    return {
        "tag": tag,
        "epochs": epochs,
        "bs": bs,
        "n_query": n_query,
        "weighted": weighted,
        "params": int(sum(p.numel() for p in mdl.parameters() if p.requires_grad)),
        "milestones": milestones,
        "final": milestones[f"ep{epochs}"],
    }


def compute_warpformer_tau(tp_np, mask_np):
    t_norm = np.clip(tp_np / 2880.0, 0.0, 1.0).astype(np.float32)
    bsz, t_len, c_dim = mask_np.shape
    tmp = mask_np * t_norm[:, :, None]
    new_mask = mask_np.copy()
    new_mask[:, 0, :] = 1.0
    tmp[new_mask == 0] = np.nan
    flat = tmp.transpose(1, 0, 2).reshape(t_len, bsz * c_dim)
    filled = pd.DataFrame(flat).ffill().to_numpy(dtype=np.float32)
    tmp = filled.reshape(t_len, bsz, c_dim).transpose(1, 0, 2)
    tmp[:, 1:, :] -= tmp[:, :-1, :]
    return np.nan_to_num(tmp * mask_np, 0.0).astype(np.float32)


def run_warpformer_50ep_fold1(tr, va, te, di, ds, device, repo_root, epochs=50, bs=32, lr=1e-3, seed=43):
    seed_everything(seed)
    wf_root = os.path.join(repo_root, "Warpformer")
    if wf_root not in sys.path:
        sys.path.insert(0, wf_root)
    from warpformer.Models import Hie_Encoder

    def _prep(st):
        x, m, t, s, y = st
        return TensorDataset(
            torch.from_numpy(x),
            torch.from_numpy(m),
            torch.from_numpy(np.clip(t / 2880.0, 0.0, 1.0).astype(np.float32)),
            torch.from_numpy(compute_warpformer_tau(t, m)),
            torch.from_numpy(s),
            torch.from_numpy(y),
        )

    tr_ds, va_ds, te_ds = _prep(tr), _prep(va), _prep(te)
    opt_ns = SimpleNamespace(
        device=device,
        task="physio",
        num_types=di,
        n_classes=2,
        d_model=64,
        d_inner_hid=64,
        d_k=8,
        d_v=8,
        n_head=1,
        n_layers=3,
        dropout=0.0,
        warp_num=[0, 14, 72],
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
        opt=opt_ns,
        num_types=di,
        d_model=64,
        d_inner=64,
        n_layers=3,
        n_head=1,
        d_k=8,
        d_v=8,
        dropout=0.0,
    ).to(device)

    class WarpformerWithStatic(nn.Module):
        def __init__(self, encoder, d_s):
            super().__init__()
            self.encoder = encoder
            self.stat_proj = nn.Sequential(nn.Linear(d_s, 32), nn.GELU(), nn.Dropout(0.2))
            self.cls = nn.Linear(64 + 32, 2)

        def forward(self, xb, mb, tpn, taub, sb):
            vs = mb.sum(dim=(0, 2)) > 0
            lmax = int(torch.where(vs)[0].max().item()) + 1 if vs.any() else 1
            return self.cls(
                torch.cat(
                    [self.encoder(tpn[:, :lmax], xb[:, :lmax], mb[:, :lmax], tau=taub[:, :lmax]), self.stat_proj(sb.float())],
                    dim=-1,
                )
            )

    mdl = WarpformerWithStatic(enc, ds).to(device)
    tr_ld = DataLoader(tr_ds, batch_size=bs, shuffle=True)
    va_ld = DataLoader(va_ds, batch_size=max(bs * 2, 32), shuffle=False)
    te_ld = DataLoader(te_ds, batch_size=max(bs * 2, 32), shuffle=False)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    ytr = tr[4]
    pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], device=device))

    def _eval(ld):
        mdl.eval()
        ps, ys = [], []
        with torch.no_grad():
            for xb, mb, tpn, taub, sb, yb in ld:
                logits = mdl(xb.to(device), mb.to(device), tpn.to(device), taub.to(device), sb.to(device))
                ps.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
                ys.append(yb.numpy())
        return np.concatenate(ps), np.concatenate(ys)

    best_v, best_st = -1.0, None
    milestones = {}
    t0 = time.time()
    for ep in range(1, epochs + 1):
        mdl.train()
        for xb, mb, tpn, taub, sb, yb in tr_ld:
            opt.zero_grad(set_to_none=True)
            logits = mdl(xb.to(device), mb.to(device), tpn.to(device), taub.to(device), sb.to(device))
            loss = crit(logits, yb.long().to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
        sched.step()
        pv, yv = _eval(va_ld)
        v1 = roc_auc_score(yv, pv) * 100.0
        if v1 > best_v:
            best_v = v1
            best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        if ep in (10, 20, 30, 40, 50) or ep == epochs:
            cur_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            mdl.load_state_dict(best_st)
            pt, yt = _eval(te_ld)
            milestones[f"ep{ep}"] = {
                "best_val_auroc": round(best_v, 4),
                "test_auroc": round(roc_auc_score(yt, pt) * 100.0, 4),
                "test_auprc": round(average_precision_score(yt, pt) * 100.0, 4),
                "sec": round(time.time() - t0, 1),
            }
            mdl.load_state_dict(cur_st)
            print(f"[Warpformer-P12 F1 ep={ep}/{epochs}] best_val={best_v:.2f}% test={milestones[f'ep{ep}']['test_auroc']:.2f}/{milestones[f'ep{ep}']['test_auprc']:.2f} ({time.time()-t0:.1f}s)", flush=True)
    return {
        "model": "Warpformer+Static",
        "fold": 1,
        "epochs": epochs,
        "bs": bs,
        "params": int(sum(p.numel() for p in mdl.parameters() if p.requires_grad)),
        "milestones": milestones,
        "final": milestones[f"ep{epochs}"],
    }


def run_ours9d_50ep_p12(p12_5tuple, device, epochs=50, bs=128):
    use_amp = device.type == "cuda"
    amp_dev = "cuda" if use_amp else "cpu"
    folds = []
    for sp in range(1, 6):
        tr, va, te, d_inp, d_stat = get_fold_tensors(p12_5tuple, sp)
        seed_everything(42 + sp)
        mdl = MomentIntervalFormer(d_inp, d_stat, num_classes=1, mom_dim=9).to(device)
        tr_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in tr]), batch_size=bs, shuffle=True)
        va_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in va]), batch_size=bs * 2, shuffle=False)
        te_ld = DataLoader(TensorDataset(*[torch.from_numpy(a) for a in te]), batch_size=bs * 2, shuffle=False)
        opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        ytr = tr[4]
        pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
        crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))
        scaler = torch.amp.GradScaler(amp_dev, enabled=use_amp)

        def _eval(ld):
            mdl.eval()
            ps, ys = [], []
            with torch.no_grad():
                for xb, mb, tb, sb, yb in ld:
                    with torch.amp.autocast(amp_dev, dtype=torch.float16, enabled=use_amp):
                        logits = mdl(xb.to(device), mb.to(device), tb.to(device), sb.to(device))
                    ps.append(torch.sigmoid(logits.float()).cpu().numpy())
                    ys.append(yb.numpy())
            return np.concatenate(ps), np.concatenate(ys)

        best_v, best_st = -1.0, None
        milestones = {}
        t0 = time.time()
        for ep in range(1, epochs + 1):
            mdl.train()
            for xb, mb, tb, sb, yb in tr_ld:
                xb, mb, tb, sb = xb.to(device), mb.to(device), tb.to(device), sb.to(device)
                yb = yb.float().to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(amp_dev, dtype=torch.float16, enabled=use_amp):
                    loss = crit(mdl(xb, mb, tb, sb), yb)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            sched.step()
            pv, yv = _eval(va_ld)
            v1 = roc_auc_score(yv, pv) * 100.0
            if v1 > best_v:
                best_v = v1
                best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            if ep in (20, 30, 40, 50) or ep == epochs:
                cur_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                mdl.load_state_dict(best_st)
                pt, yt = _eval(te_ld)
                milestones[f"ep{ep}"] = {
                    "best_val_auroc": round(best_v, 4),
                    "test_auroc": round(roc_auc_score(yt, pt) * 100.0, 4),
                    "test_auprc": round(average_precision_score(yt, pt) * 100.0, 4),
                    "sec": round(time.time() - t0, 1),
                }
                mdl.load_state_dict(cur_st)
        print(f"[Ours-9D P12 50ep F{sp}] ep20={milestones.get('ep20')} -> ep50={milestones[f'ep{epochs}']}", flush=True)
        folds.append({"fold": sp, "milestones": milestones})

    summary = {}
    for k in [f"ep{e}" for e in (20, 30, 40, 50) if f"ep{e}" in folds[0]["milestones"]]:
        aurocs = [f["milestones"][k]["test_auroc"] for f in folds]
        auprcs = [f["milestones"][k]["test_auprc"] for f in folds]
        secs = [f["milestones"][k]["sec"] for f in folds]
        summary[k] = {
            "auroc_mean": round(float(np.mean(aurocs)), 2),
            "auroc_std": round(float(np.std(aurocs, ddof=1)), 2),
            "auprc_mean": round(float(np.mean(auprcs)), 2),
            "auprc_std": round(float(np.std(auprcs, ddof=1)), 2),
            "sec_mean": round(float(np.mean(secs)), 1),
        }
    return {"folds": folds, "summary": summary}


def worker_gpu1_warpformer(p12_5tuple, repo_root, out_q):
    dev = torch.device("cuda:1")
    res = run_warpformer_50ep_fold1(*get_fold_tensors(p12_5tuple, 1)[:3], 36, 9, dev, repo_root, epochs=50, bs=32, lr=1e-3, seed=43)
    out_q.put(res)


def run_smoke_test():
    seed_everything(42)
    rng = np.random.default_rng(42)
    n, t_len, c_dim, d_stat = 36, 48, 36, 9
    x = rng.normal(size=(n, t_len, c_dim)).astype(np.float32)
    m = (rng.random((n, t_len, c_dim)) > 0.7).astype(np.float32)
    t = np.linspace(0.0, 48.0, t_len, dtype=np.float32)[None, :].repeat(n, axis=0)
    s = rng.normal(size=(n, d_stat)).astype(np.float32)
    y = np.array([i % 2 for i in range(n)], dtype=np.int64)
    tr, va, te, di, ds = standardize_splits(
        x[:24] * m[:24], m[:24], t[:24], s[:24], y[:24],
        x[24:30] * m[24:30], m[24:30], t[24:30], s[24:30], y[24:30],
        x[30:] * m[30:], m[30:], t[30:], s[30:], y[30:],
    )
    mdl = MomentIntervalFormer(di, ds, num_classes=1, mom_dim=9)
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    crit = nn.BCEWithLogitsLoss()
    for _ in range(2):
        opt.zero_grad()
        out = mdl(
            torch.from_numpy(tr[0]),
            torch.from_numpy(tr[1]),
            torch.from_numpy(tr[2]),
            torch.from_numpy(tr[3]),
        )
        loss = crit(out, torch.from_numpy(tr[4]).float())
        loss.backward()
        opt.step()
    with torch.no_grad():
        val_out = mdl(
            torch.from_numpy(va[0]),
            torch.from_numpy(va[1]),
            torch.from_numpy(va[2]),
            torch.from_numpy(va[3]),
        )
        assert val_out.shape == (6,)
        probs = torch.sigmoid(val_out).numpy()
        auroc = roc_auc_score(va[4], probs) * 100.0
    print(f"[SMOKE PASS] Convergence probe check OK | params={sum(p.numel() for p in mdl.parameters() if p.requires_grad):,} | val_auroc={auroc:.2f}%")


def main():
    parser = argparse.ArgumentParser(description="50-epoch convergence and P19 mTAND diagnostic probes.")
    parser.add_argument("--data_root", default=os.environ.get("IMTS_DATA_ROOT", "./data"))
    parser.add_argument("--out_dir", default=os.environ.get("IMTS_OUT_DIR", "./results"))
    parser.add_argument("--repo_root", default=os.environ.get("IMTS_REPO_ROOT", "./external_repos"))
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "supplementary_convergence_probes.json")
    ngpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"[Env] ngpus={ngpus}, torch={torch.__version__}", flush=True)

    shas = {
        "mTAN": clone_repo("https://github.com/reml-lab/mTAN.git", os.path.join(args.repo_root, "mTAN")),
        "Warpformer": clone_repo("https://github.com/imJiawen/Warpformer.git", os.path.join(args.repo_root, "Warpformer")),
        "Raindrop": clone_repo("https://github.com/mims-harvard/Raindrop.git", os.path.join(args.repo_root, "Raindrop")),
    }
    p12_5tuple = build_p12_disjoint_cache(args.data_root)
    p19_csv = os.path.join(args.data_root, "p19", "Dataset.csv")
    if not os.path.exists(p19_csv):
        p19_csv = os.path.join(args.data_root, "Dataset.csv")
    p19_5tuple = build_p19_cache(csv_path=p19_csv, cache=os.path.join(args.data_root, "p19_cache.npz"))

    results = {"repo_shas": shas, "ngpus": ngpus, "probe1_mtand_p19": {}, "probe2_50ep_p12": {}}

    dev0 = torch.device("cuda:0" if ngpus >= 1 else "cpu")
    wf_proc, wf_q = None, None
    if ngpus >= 2:
        ctx = mp.get_context("spawn")
        wf_q = ctx.Queue()
        wf_proc = ctx.Process(target=worker_gpu1_warpformer, args=(p12_5tuple, args.repo_root, wf_q))
        wf_proc.start()
        print("[GPU1] Launched Warpformer+Static P12 Fold-1 50-epoch worker.", flush=True)

    tr19, va19, te19, di19, ds19 = get_fold_tensors(p19_5tuple, 1)
    t_max_19 = max(float(tr19[2].max()), 1.0)
    for key, ep, nq, wt in [
        ("mtand_20ep_baseline", 20, 128, True),
        ("mtand_50ep", 50, 128, True),
        ("mtand_query60_20ep", 20, 60, True),
        ("mtand_unweighted_20ep", 20, 128, False),
    ]:
        results["probe1_mtand_p19"][key] = run_mtan_probe(
            tr19, va19, te19, di19, ds19, t_max_19, dev0, args.repo_root, key,
            epochs=ep, bs=128, lr=1e-3, n_query=nq, weighted=wt, seed=43,
        )
        save_json(out_json, results)

    results["probe2_50ep_p12"]["Ours-9D_5fold_50ep"] = run_ours9d_50ep_p12(p12_5tuple, dev0, epochs=50, bs=128)
    save_json(out_json, results)

    tr12, va12, te12, di12, ds12 = get_fold_tensors(p12_5tuple, 1)
    results["probe2_50ep_p12"]["mTAND_Static_F1_50ep"] = run_mtan_probe(
        tr12, va12, te12, di12, ds12, 2880.0, dev0, args.repo_root, "mTAND-P12-F1-50ep",
        epochs=50, bs=64, lr=1e-3, n_query=128, weighted=True, seed=43,
    )
    save_json(out_json, results)

    if wf_proc is not None:
        results["probe2_50ep_p12"]["Warpformer_Static_F1_50ep"] = wf_q.get()
        wf_proc.join()
    else:
        results["probe2_50ep_p12"]["Warpformer_Static_F1_50ep"] = run_warpformer_50ep_fold1(
            tr12, va12, te12, di12, ds12, dev0, args.repo_root, epochs=50, bs=32, lr=1e-3, seed=43,
        )
    save_json(out_json, results)
    print(f"ALL CONVERGENCE PROBES COMPLETE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
