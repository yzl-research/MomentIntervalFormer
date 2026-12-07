# -*- coding: utf-8 -*-
"""Generate vector figures (PDF and 600-DPI PNG, optional EPS) from ./results/ logs."""
from __future__ import annotations

import argparse

import json
import pathlib
import re
import shutil
import subprocess
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

PALETTE = {
    "orange": "#B7791F",
    "sky_blue": "#4E79A7",
    "bluish_green": "#2A7B76",
    "blue": "#1B365D",
    "vermillion": "#C05621",
    "reddish_purple": "#7A4E6D",
    "black": "#111827",
}

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"
OUT_DIR = REPO_ROOT / "figures_reproduced"
MAIN_LOG = RESULTS_DIR / "main_benchmarks_log.txt"
DISJOINT_JSON = RESULTS_DIR / "p12_disjoint_and_pam_checks.json"
SUPP_JSON = RESULTS_DIR / "supplementary_controls.json"
MLP_BASELINES_JSON = RESULTS_DIR / "p12_disjoint_baselines_and_mlp.json"
OFF_DIR = RESULTS_DIR / "official_baselines"
OFF_P12_COMP_JSON = OFF_DIR / "official_p12_baselines_results.json"
OFF_P12_SEFT_JSON = OFF_DIR / "official_seft_results.json"
OFF_P12_HIP_JSON = OFF_DIR / "official_p12_hipatch_results.json"
OFF_P19_P1_JSON = OFF_DIR / "official_p19_baselines_results.json"
OFF_P19_P2_JSON = OFF_DIR / "official_p19_hipatch_results.json"
OFF_PAM_P1_JSON = OFF_DIR / "official_pam_baselines_results.json"
OFF_PAM_P2_JSON = OFF_DIR / "official_pam_hipatch_results.json"
CAL_JSON = RESULTS_DIR / "calibration_and_unified_controls.json"

PAPER_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
}


def save_figure(
    fig: plt.Figure,
    base_path: pathlib.Path,
    formats: tuple[str, ...] = ("pdf", "eps", "png"),
    dpi: int = 600,
) -> dict[str, Any]:
    """Save a Matplotlib figure in vector (PDF, EPS) and 600 DPI PNG formats."""
    base_path.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    for fmt in formats:
        out_p = base_path.with_suffix(f".{fmt}")
        fig.savefig(out_p, format=fmt, dpi=dpi, facecolor="white")
        outputs.append({"path": str(out_p), "format": fmt})
    return {"base_path": str(base_path), "outputs": outputs}


# Native two-column MBEC \textwidth = 210mm - 32mm = 178mm = 7.0079 in
FIG_WIDTH_IN = 7.00


def parse_main_log(path: pathlib.Path) -> dict[str, Any]:
    txt = path.read_text(encoding="utf-8", errors="ignore")
    main: dict[tuple[str, str], dict[str, Any]] = {}
    sem: dict[str, dict[str, float]] = {}
    arch_abl: dict[str, dict[str, float]] = {}
    drop: dict[tuple[int, str], dict[str, float]] = {}

    pat_main = re.compile(
        r"--> \[([^|\]]+)\|\s*([^\]]+)\]\s+Val=([\d.]+)±([\d.]+)\s+\|\s+M1=([\d.]+)±([\d.]+)\s+\|\s+M2=([\d.]+)±([\d.]+).*?raw1=\[([^\]]+)\]"
    )
    pat_sem = re.compile(
        r"--> \[SemGroup\s+([^\]]+?)\s*\]\s+AUROC=([\d.]+)±([\d.]+)\s+\|\s+AUPRC=([\d.]+)±([\d.]+)"
    )
    pat_arch = re.compile(
        r"--> \[ArchAbl\s+([^\]]+?)\s*\]\s+AUROC=([\d.]+)±([\d.]+)\s+\|\s+AUPRC=([\d.]+)±([\d.]+)"
    )
    pat_drop = re.compile(
        r"--> \[Drop\s+(\d+)%\s*\|\s*([^\]]+?)\s*\]\s+AUROC=([\d.]+)±([\d.]+)\s+\|\s+AUPRC=([\d.]+)±([\d.]+)"
    )

    for line in txt.splitlines():
        m = pat_main.search(line)
        if m:
            model = m.group(1).strip()
            dset = m.group(2).strip()
            raw1 = [float(x.strip()) for x in m.group(9).split(",")]
            main[(model, dset)] = {
                "m1": float(m.group(5)),
                "s1": float(m.group(6)),
                "m2": float(m.group(7)),
                "s2": float(m.group(8)),
                "raw1": raw1,
            }
            continue
        m = pat_sem.search(line)
        if m:
            key = m.group(1).strip().split()[0]
            sem[key] = {
                "auc_m": float(m.group(2)),
                "auc_s": float(m.group(3)),
                "prc_m": float(m.group(4)),
                "prc_s": float(m.group(5)),
            }
            continue
        m = pat_arch.search(line)
        if m:
            key = m.group(1).strip().split()[0]
            arch_abl[key] = {
                "auc_m": float(m.group(2)),
                "auc_s": float(m.group(3)),
                "prc_m": float(m.group(4)),
                "prc_s": float(m.group(5)),
            }
            continue
        m = pat_drop.search(line)
        if m:
            rate = int(m.group(1))
            model = m.group(2).strip()
            drop[(rate, model)] = {
                "auc_m": float(m.group(3)),
                "auc_s": float(m.group(4)),
                "prc_m": float(m.group(5)),
                "prc_s": float(m.group(6)),
            }
    return {"main": main, "sem": sem, "arch_abl": arch_abl, "drop": drop}


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fc: str = "#F7F9FB",
    ec: str = "#1F2937",
    lw: float = 0.9,
    ls: str = "-",
    title_fs: float = 7.4,
    sub_fs: float = 6.3,
    bold: bool = True,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=3,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.67,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold" if bold else "normal",
            color="#111827",
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.27,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_fs,
            color="#374151",
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold" if bold else "normal",
            color="#111827",
            zorder=4,
        )


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#1F2937",
    lw: float = 1.0,
    ls: str = "-",
    rad: float = 0.0,
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.40,head_width=0.25",
            color=color,
            lw=lw,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=5,
    )


def build_fig1_architecture() -> list[dict[str, Any]]:
    """Build Fig. 1 from TikZ (fig1_architecture.tex) when pdflatex is available, else Matplotlib fallback."""
    tex_src = SCRIPTS_DIR / "fig1_architecture.tex"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdflatex = shutil.which("pdflatex")
    if pdflatex and tex_src.exists():
        try:
            shutil.copy2(tex_src, OUT_DIR / "fig1_architecture.tex")
            subprocess.run(
                [pdflatex, "-interaction=nonstopmode", "fig1_architecture.tex"],
                cwd=str(OUT_DIR),
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            pdf_path = OUT_DIR / "fig1_architecture.pdf"
            outputs = [{"path": str(pdf_path), "format": "pdf"}]
            pdftops = shutil.which("pdftops")
            pdftoppm = shutil.which("pdftoppm")
            if pdftops:
                eps_path = OUT_DIR / "fig1_architecture.eps"
                subprocess.run([pdftops, "-eps", str(pdf_path), str(eps_path)], check=True)
                outputs.append({"path": str(eps_path), "format": "eps"})
            if pdftoppm:
                subprocess.run(
                    [pdftoppm, "-png", "-r", "600", "-singlefile", str(pdf_path), str(OUT_DIR / "fig1_architecture")],
                    check=True,
                )
                outputs.append({"path": str(OUT_DIR / "fig1_architecture.png"), "format": "png"})
            return [{"base_path": str(OUT_DIR / "fig1_architecture"), "outputs": outputs}]
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            print(f"[warn] TikZ compilation failed ({exc}); falling back to Matplotlib Fig. 1.")
        finally:
            for ext in (".aux", ".log", ".tex"):
                aux = OUT_DIR / f"fig1_architecture{ext}"
                if aux.exists():
                    aux.unlink()

    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 3.05), layout="constrained")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        blue = PALETTE["blue"]
        vermillion = PALETTE["vermillion"]
        teal = PALETTE["bluish_green"]
        purple = PALETTE["reddish_purple"]
        ink = "#1F2937"

        # Containers
        ax.add_patch(
            FancyBboxPatch(
                (0.155, 0.545),
                0.602,
                0.375,
                boxstyle="round,pad=0.005,rounding_size=0.018",
                facecolor="#F2F7FB",
                edgecolor=blue,
                linewidth=0.9,
                linestyle="--",
                zorder=1,
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (0.155, 0.04),
                0.602,
                0.44,
                boxstyle="round,pad=0.005,rounding_size=0.018",
                facecolor="#FDF5F0",
                edgecolor=vermillion,
                linewidth=0.9,
                linestyle="--",
                zorder=1,
            )
        )
        ax.text(
            0.456,
            0.893,
            "Branch A: Continuous-Time Pre-Norm Temporal Transformer (V0 Backbone)",
            ha="center",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color=blue,
            zorder=4,
        )
        ax.text(
            0.456,
            0.452,
            r"Branch B: Imputation-Free Observed-Moment Encoder & $O(C^2)$ Channel Attention",
            ha="center",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color=vermillion,
            zorder=4,
        )

        # Input block
        _box(
            ax,
            0.006,
            0.27,
            0.130,
            0.40,
            "IMTS Input",
            r"$X \in \mathbb{R}^{T\times C},\; M \in \{0,1\}^{T\times C}$"
            + "\n"
            + r"$t \in \mathbb{R}_{\geq 0}^T,\; s \in \mathbb{R}^{D_s}$"
            + "\n60%–88% missing",
            fc="#F8FAFC",
            ec=ink,
            lw=1.0,
            title_fs=7.2,
            sub_fs=5.7,
        )

        # Branch A boxes (aligned with Algorithm 1 Lines 2-5)
        _box(
            ax,
            0.168,
            0.575,
            0.158,
            0.225,
            "Value-Mask Linear\n(No Input-LN)",
            r"$y_i = W_{\mathrm{val}}[X_i \parallel M_i] + b_{\mathrm{val}}$",
            fc="#E6F1F8",
            ec=blue,
            title_fs=6.6,
            sub_fs=5.9,
        )
        _box(
            ax,
            0.350,
            0.575,
            0.152,
            0.225,
            "Continuous Time Enc.",
            r"$\mathrm{Drop}(y_i + \mathrm{TE}(t_i))$",
            fc="#E6F1F8",
            ec=blue,
            bold=False,
            title_fs=6.7,
            sub_fs=6.0,
        )
        _box(
            ax,
            0.526,
            0.575,
            0.220,
            0.225,
            "2-L Pre-Norm ($d=64$)",
            r"Mask $\neg v$, LN $\rightarrow$ Masked MeanPool"
            + "\n"
            + r"$h_{\mathrm{temp}} \in \mathbb{R}^{64}$",
            fc="#D2E8F5",
            ec=blue,
            title_fs=6.7,
            sub_fs=5.7,
        )

        # Branch B boxes (aligned with Algorithm 1 Lines 7-13)
        _box(
            ax,
            0.168,
            0.225,
            0.172,
            0.185,
            r"9-D Core ($M_{i,c}=1$)",
            r"Dens.(2), Val.(5), Bnd.(2)",
            fc="#FCEAE3",
            ec=vermillion,
            title_fs=6.6,
            sub_fs=5.9,
        )
        _box(
            ax,
            0.168,
            0.055,
            0.172,
            0.145,
            "Optional +5-D Ext.",
            r"PP($\bar{\delta}_c, \hat{\sigma}_{\delta,c}, B_c$), Dir($\rho^{(c)}_{t,x}, \Delta\mu_c$)",
            fc="#FFF7F3",
            ec=vermillion,
            ls="--",
            lw=0.8,
            bold=False,
            title_fs=6.3,
            sub_fs=5.7,
        )
        # Explicit concat junction node for u_c (9-D or 14-D)
        _box(
            ax,
            0.353,
            0.205,
            0.024,
            0.065,
            r"$\parallel$",
            "",
            fc="#FFF7F3",
            ec=vermillion,
            lw=0.85,
            title_fs=7.2,
        )
        ax.text(
            0.365,
            0.295,
            r"$u_c \in \mathbb{R}^{9/14}$",
            ha="center",
            va="bottom",
            fontsize=5.6,
            color="#7C2D12",
            zorder=5,
        )

        _box(
            ax,
            0.394,
            0.095,
            0.174,
            0.285,
            "Gated Channel Proj.",
            r"$(\mathrm{GELU}(\mathrm{LN}(W_m u_c + b_m)) + e_c)$"
            + "\n"
            + r"$\odot\,\varphi(W_g u_c + b_g)$",
            fc="#FCEAE3",
            ec=vermillion,
            bold=False,
            title_fs=6.5,
            sub_fs=5.65,
        )
        _box(
            ax,
            0.582,
            0.095,
            0.166,
            0.285,
            r"$O(C^2)$ Chan. Attn ($d_c=48$)",
            "1-L Pre-Norm + LN\n"
            + r"$[h_{\mathrm{attn}}(\mathrm{all}\;C) \parallel h_{\mathrm{mean}}(n_c>0)]$"
            + "\n"
            + r"$h_{\mathrm{chan}} \in \mathbb{R}^{96}$",
            fc="#F8D8CC",
            ec=vermillion,
            title_fs=5.8,
            sub_fs=5.35,
        )

        # Right side: Optional static, Fusion, Prediction
        _box(
            ax,
            0.786,
            0.665,
            0.206,
            0.165,
            "Optional Static $s$",
            r"Lin.+GELU+Drop $\rightarrow h_{\mathrm{stat}} \in \mathbb{R}^{32}$",
            fc="#E6F5F0",
            ec=teal,
            ls="--",
            bold=False,
            title_fs=6.8,
            sub_fs=5.8,
        )
        _box(
            ax,
            0.786,
            0.350,
            0.206,
            0.220,
            "Concat & 2-Layer Head",
            r"$[h_{\mathrm{temp}} \parallel h_{\mathrm{chan}} \parallel (h_{\mathrm{stat}})]$"
            + "\n"
            + r"64-D GELU + Drop(0.2) $\rightarrow \hat{y}$",
            fc="#FEF9E7",
            ec="#B7791F",
            title_fs=6.7,
            sub_fs=5.65,
        )
        _box(
            ax,
            0.786,
            0.095,
            0.206,
            0.165,
            r"Prediction $\hat{y}$",
            r"$\sim$106K total params",
            fc="#F6ECF2",
            ec=purple,
            title_fs=7.1,
            sub_fs=6.0,
        )

        # Input -> Branch A (X, M and explicit t route) & Branch B (X, M, t)
        _arrow(ax, 0.136, 0.56, 0.168, 0.688, blue)
        ax.text(0.145, 0.642, r"$X,M$", fontsize=5.4, color=blue, ha="center", va="bottom", zorder=5)

        # Explicit blue t arrow routed cleanly along y=0.835 into Continuous Time Enc.
        ax.plot([0.136, 0.146, 0.146, 0.426], [0.625, 0.625, 0.835, 0.835], color=blue, lw=0.95, ls="-", zorder=2)
        _arrow(ax, 0.426, 0.835, 0.426, 0.800, blue)
        ax.text(0.285, 0.844, r"raw $t_i$", fontsize=5.6, color=blue, ha="center", va="bottom", zorder=5)

        _arrow(ax, 0.136, 0.37, 0.168, 0.318, vermillion)
        _arrow(ax, 0.136, 0.31, 0.168, 0.128, vermillion, ls="--", lw=0.8)
        ax.text(0.149, 0.415, r"$X,M,t$", fontsize=5.3, color=vermillion, ha="center", va="bottom", zorder=5)

        # Static dashed routing across top margin y=0.955 with explicit s label
        ax.plot([0.071, 0.071, 0.889], [0.67, 0.955, 0.955], color=teal, lw=0.95, ls="--", zorder=2)
        _arrow(ax, 0.889, 0.955, 0.889, 0.830, teal, ls="--")
        ax.text(0.088, 0.880, r"$s$", fontsize=6.1, fontweight="bold", color=teal, ha="left", va="center", zorder=5)

        # Intra-branch connections
        _arrow(ax, 0.326, 0.688, 0.350, 0.688, blue)
        _arrow(ax, 0.502, 0.688, 0.526, 0.688, blue)

        _arrow(ax, 0.340, 0.318, 0.353, 0.248, vermillion)
        _arrow(ax, 0.340, 0.128, 0.353, 0.228, vermillion, ls="--", lw=0.8)
        _arrow(ax, 0.377, 0.238, 0.394, 0.238, vermillion)
        _arrow(ax, 0.568, 0.238, 0.582, 0.238, vermillion)

        # Fusion arrows with explicit tensor-dimension tags
        _arrow(ax, 0.746, 0.688, 0.786, 0.505, blue)
        ax.text(0.766, 0.630, r"$\mathbb{R}^{64}$", fontsize=5.6, color=blue, ha="center", va="bottom", zorder=5)

        _arrow(ax, 0.748, 0.238, 0.786, 0.415, vermillion)
        ax.text(0.768, 0.295, r"$\mathbb{R}^{96}$", fontsize=5.6, color=vermillion, ha="center", va="bottom", zorder=5)

        _arrow(ax, 0.889, 0.665, 0.889, 0.570, teal, ls="--")
        ax.text(0.903, 0.618, r"$\mathbb{R}^{32}$", fontsize=5.6, color=teal, ha="left", va="center", zorder=5)

        _arrow(ax, 0.889, 0.350, 0.889, 0.260, purple)

        rep = save_figure(fig, OUT_DIR / "fig1_architecture", formats=("pdf", "eps", "png"), dpi=600)
        plt.close(fig)
        return [rep]


def load_official_benchmarks(main_res: dict[str, Any], disjoint_res: dict[str, Any], cal_res: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    """Assemble the complete 4-dataset x 5-official-repository benchmark dictionary."""
    p12_c = json.loads(OFF_P12_COMP_JSON.read_text(encoding="utf-8"))
    p12_s = json.loads(OFF_P12_SEFT_JSON.read_text(encoding="utf-8"))
    p12_h = json.loads(OFF_P12_HIP_JSON.read_text(encoding="utf-8"))
    p19_1 = json.loads(OFF_P19_P1_JSON.read_text(encoding="utf-8"))
    p19_2 = json.loads(OFF_P19_P2_JSON.read_text(encoding="utf-8"))
    pam_1 = json.loads(OFF_PAM_P1_JSON.read_text(encoding="utf-8"))
    pam_2 = json.loads(OFF_PAM_P2_JSON.read_text(encoding="utf-8"))

    ctrl_secs: dict[tuple[str, str], float] = {}
    for line in MAIN_LOG.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.search(r"--> \[(V0|Ours-9D|Ours-14D|Ours-14D-NoGate) \| (P12|P19|PAM-NoOverlap|PAM-LOSO)\].*?\(([0-9.]+)s\)", line)
        if m:
            ctrl_secs[(m.group(1), m.group(2))] = float(m.group(3))

    def _cal_entry(ds_cal: str, mk: str, ds_log: str | None = None, s2_entry: dict[str, Any] | None = None) -> dict[str, Any]:
        e = cal_res["part_a"][ds_cal][mk]
        sec = s2_entry["sec_per_fold"] if s2_entry is not None else ctrl_secs.get((mk, ds_log or ds_cal), e["sec"])
        return {
            "m1": e["m1"],
            "s1": e["m1_std"],
            "m2": e["m2"],
            "s2": e["m2_std"],
            "raw1": e["raw_m1"],
            "raw2": e["raw_m2"],
            "sec_per_fold": sec,
        }

    return {
        "P12-Disjoint": {
            "V0": disjoint_res["p12_disjoint"]["V0"],
            "SeFT": p12_s["models"]["SeFT-Official"],
            "mTAND": p12_c["models"]["mTAND-Official+Static"],
            "Raindrop_v2": p12_c["models"]["Raindrop_v2-Aligned"],
            "Warpformer": p12_c["models"]["Warpformer-Official+Static"],
            "Hi-Patch": p12_h["models"]["Hi-Patch-Official"],
            "Ours-9D": disjoint_res["p12_disjoint"]["Ours-9D"],
            "Ours-14D": disjoint_res["p12_disjoint"]["Ours-14D"],
        },
        "P19-Disjoint": {
            "V0": _cal_entry("P19-Disjoint", "V0", "P19"),
            "SeFT": p19_1["models"]["SeFT-Official"],
            "mTAND": p19_1["models"]["mTAND-Official+Static"],
            "Raindrop_v2": p19_1["models"]["Raindrop_v2-Aligned"],
            "Warpformer": p19_1["models"]["Warpformer-Official+Static"],
            "Hi-Patch": p19_2["models"]["Hi-Patch-Official"],
            "Ours-9D": _cal_entry("P19-Disjoint", "Ours-9D", "P19"),
            "Ours-14D": _cal_entry("P19-Disjoint", "Ours-14D", "P19"),
        },
        "PAM-NoOverlap": {
            "V0": _cal_entry("PAM-NoOverlap", "V0", "PAM-NoOverlap"),
            "SeFT": pam_1["datasets"]["PAM-NoOverlap"]["SeFT-Official"],
            "mTAND": pam_1["datasets"]["PAM-NoOverlap"]["mTAND-Official"],
            "Raindrop_v2": pam_1["datasets"]["PAM-NoOverlap"]["Raindrop_v2-Aligned"],
            "Warpformer": pam_1["datasets"]["PAM-NoOverlap"]["Warpformer-Official"],
            "Hi-Patch": pam_2["datasets"]["PAM-NoOverlap"]["Hi-Patch-Official"],
            "Ours-9D": _cal_entry("PAM-NoOverlap", "Ours-9D", "PAM-NoOverlap"),
            "Ours-14D": _cal_entry("PAM-NoOverlap", "Ours-14D", "PAM-NoOverlap"),
        },
        "PAM-LOSO": {
            "V0": _cal_entry("PAM-LOSO", "V0", "PAM-LOSO"),
            "SeFT": pam_1["datasets"]["PAM-LOSO"]["SeFT-Official"],
            "mTAND": pam_1["datasets"]["PAM-LOSO"]["mTAND-Official"],
            "Raindrop_v2": pam_1["datasets"]["PAM-LOSO"]["Raindrop_v2-Aligned"],
            "Warpformer": pam_1["datasets"]["PAM-LOSO"]["Warpformer-Official"],
            "Hi-Patch": pam_2["datasets"]["PAM-LOSO"]["Hi-Patch-Official"],
            "Ours-9D": _cal_entry("PAM-LOSO", "Ours-9D", "PAM-LOSO"),
            "Ours-14D-NoGate": _cal_entry("PAM-LOSO", "Ours-14D-NoGate", "PAM-LOSO"),
            "Ours-14D": _cal_entry("PAM-LOSO", "Ours-14D", "PAM-LOSO"),
        },
    }


def build_fig2_benchmarks(official: dict[str, dict[str, dict[str, Any]]], formats: tuple[str, ...] = ("pdf", "png")) -> list[dict[str, Any]]:
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH_IN, 4.85), layout="constrained")

        models = ["V0", "SeFT", "mTAND", "Raindrop_v2", "Warpformer", "Hi-Patch", "Ours-9D", "Ours-14D"]
        labels_p12_p19 = ["V0 (Branch A)", "SeFT (Official)", "mTAND+Static", "Raindrop v2 (Official)", "Warpformer+Static", "Hi-Patch (Official)", "Ours-9D", "Ours-14D"]
        labels_pam = ["V0 (Branch A)", "SeFT (Official)", "mTAND (Official)", "Raindrop v2 (Official)", "Warpformer (Official)", "Hi-Patch (Official)", "Ours-9D", "Ours-14D"]
        labels_time = ["V0 (Branch A)", "SeFT", "mTAND", "Raindrop v2", "Warpformer", "Hi-Patch", "Ours-9D", "Ours-14D"]

        specs = [
            (
                axes[0, 0],
                "(a) Record-Disjoint P12 (5-Fold, 0% Overlap)",
                "AUPRC (%)",
                labels_p12_p19,
                [official["P12-Disjoint"][k]["m2"] for k in models],
                [official["P12-Disjoint"][k]["s2"] for k in models],
                (38.5, 62.5),
            ),
            (
                axes[0, 1],
                "(b) Record-Disjoint P19 (5-Fold, 0% Overlap)",
                "AUPRC (%)",
                labels_p12_p19,
                [official["P19-Disjoint"][k]["m2"] for k in models],
                [official["P19-Disjoint"][k]["s2"] for k in models],
                (23.0, 68.5),
            ),
            (
                axes[1, 0],
                "(c) Overlap-Free PAM (5-Fold, Windowed)",
                "Accuracy (%)",
                labels_pam,
                [official["PAM-NoOverlap"][k]["m1"] for k in models],
                [official["PAM-NoOverlap"][k]["s1"] for k in models],
                (87.5, 96.8),
            ),
        ]

        y = np.arange(len(models))[::-1]
        for ax, title, xlabel, ylabels, means, stds, xlim in specs:
            best_key = models[int(np.argmax(means))]
            for yi, mk, mu, sd in zip(y, models, means, stds):
                is_9d = mk == "Ours-9D"
                is_14d = mk.startswith("Ours-14D")
                is_best = mk == best_key
                col = PALETTE["vermillion"] if is_9d else (PALETTE["bluish_green"] if is_14d else PALETTE["blue"])
                marker = "D" if is_9d else ("s" if is_14d else "o")
                ms = 5.2 if (is_9d or is_14d) else 4.2
                ax.errorbar(
                    mu, yi, xerr=sd, fmt=marker, color=col, ecolor=col, elinewidth=1.2,
                    capsize=2.8, markersize=ms, markeredgecolor="white", markeredgewidth=0.5, zorder=3,
                )
                ax.text(
                    mu + sd + (xlim[1] - xlim[0]) * 0.016, yi, f"{mu:.2f}",
                    va="center", ha="left", fontsize=6.7, fontweight="bold" if is_best else "normal", color="#111827",
                )
            ax.set_yticks(y)
            ax.set_yticklabels(ylabels, fontsize=6.9)
            ax.set_xlim(xlim)
            ax.set_ylim(-0.65, len(models) - 0.35)
            ax.set_xlabel(xlabel, fontsize=7.5)
            ax.set_title(title, fontsize=7.5, fontweight="bold", loc="left")
            ax.grid(axis="x", linestyle="--", alpha=0.35)

        ax_t = axes[1, 1]
        cohort_specs = [
            ("P12-Disjoint", "P12 (5F)", "o", 0.21, PALETTE["sky_blue"]),
            ("P19-Disjoint", "P19 (5F)", "^", 0.07, PALETTE["orange"]),
            ("PAM-NoOverlap", "PAM-5F", "D", -0.07, PALETTE["bluish_green"]),
            ("PAM-LOSO", "LOSO (8F)", "s", -0.21, PALETTE["reddish_purple"]),
        ]
        for yi, mk in zip(y, models):
            row_times = []
            for ds_key, _, m_sym, yoff, col in cohort_specs:
                t_s = float(official[ds_key][mk]["sec_per_fold"])
                row_times.append(t_s)
                ax_t.scatter(
                    t_s, yi + yoff, marker=m_sym, s=24 if mk.startswith("Ours") else 20,
                    color=col, edgecolors="#111827", linewidths=0.45, zorder=3,
                )
            ax_t.plot([min(row_times), max(row_times)], [yi, yi], color="#CBD5E1", lw=1.0, zorder=1)
            t_max = max(row_times)
            t_min = min(row_times)
            t_txt = f"{t_min:.0f}–{t_max:.0f} s" if t_max < 1000 else f"{t_min/1000:.1f}–{t_max/1000:.1f} ks"
            if mk == "Hi-Patch":
                ax_t.text(
                    t_min * 0.68, yi, t_txt, va="center", ha="right", fontsize=6.5,
                    fontweight="normal", color="#111827",
                )
            else:
                ax_t.text(
                    t_max * 1.48, yi, t_txt, va="center", ha="left", fontsize=6.5,
                    fontweight="bold" if mk == "Ours-9D" else "normal", color="#111827",
                )

        ax_t.set_xscale("log")
        ax_t.set_xlim(9.0, 220000.0)
        ax_t.set_xticks([10, 100, 1000, 10000])
        ax_t.set_xticklabels([r"$10^1$", r"$10^2$", r"$10^3$", r"$10^4$"])
        ax_t.set_yticks(y)
        ax_t.set_yticklabels(labels_time, fontsize=6.9)
        ax_t.set_ylim(-0.65, len(models) - 0.35)
        ax_t.set_xlabel("GPU Training Time per Fold (s, log scale)", fontsize=7.5)
        ax_t.set_title("(d) Computational Cost (T4 GPU s/fold)", fontsize=7.5, fontweight="bold", loc="left")
        ax_t.grid(axis="x", which="major", linestyle="--", alpha=0.35)
        t_handles = [
            plt.Line2D([0], [0], marker=m_sym, color="none", mfc=col, mec="#111827", mew=0.45, markersize=4.6, label=lbl)
            for _, lbl, m_sym, _, col in cohort_specs
        ]
        ax_t.legend(
            handles=t_handles, loc="lower right", ncol=2, fontsize=5.8,
            frameon=True, facecolor="white", edgecolor="#CBD5E1",
            borderpad=0.20, columnspacing=0.40, handletextpad=0.18,
        )

        handles = [
            plt.Line2D([0], [0], marker="D", color=PALETTE["vermillion"], linestyle="none", markersize=5.2, label="Ours-9D (Default)"),
            plt.Line2D([0], [0], marker="s", color=PALETTE["bluish_green"], linestyle="none", markersize=5.0, label="Ours-14D"),
            plt.Line2D([0], [0], marker="o", color=PALETTE["blue"], linestyle="none", markersize=4.5, label="Baselines & Official Repos (mean $\\pm$ SD, n=5)"),
        ]
        fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False, fontsize=7.0)

        rep = save_figure(fig, OUT_DIR / "fig2_benchmark_comparison", formats=formats, dpi=600)
        plt.close(fig)
        return [rep]


def build_fig3_ablation(
    main_res: dict[str, Any],
    cal_res: dict[str, Any],
    mlp_base_res: dict[str, Any],
    formats: tuple[str, ...] = ("pdf", "png"),
) -> list[dict[str, Any]]:
    sem = main_res["sem"]
    p12_main = main_res["main"]
    mlp_off = mlp_base_res["official_p12_mlp_9d"]
    b1 = cal_res["part_b"]["P12-Disjoint"]

    with plt.rc_context(PAPER_RC):
        fig, (ax1, ax2, ax3) = plt.subplots(
            1, 3, figsize=(FIG_WIDTH_IN, 3.12),
            gridspec_kw={"width_ratios": [1.38, 0.90, 0.64]},
            layout="constrained",
        )

        # Panel (a): 8 Semantic subsets + Compact Ours-9D (Official 5-Split)
        sem_items = [
            ("DensityOnly", "DensityOnly (2D)", PALETTE["blue"], "o"),
            ("TimingBoundaryOnly", "BoundaryOnly (2D)", PALETTE["blue"], "o"),
            ("PointProcessTimingOnly", "Boundary+PP (5D)", PALETTE["blue"], "o"),
            ("ValueOnly", "ValueOnly (5D)", PALETTE["bluish_green"], "s"),
            ("Density+Value", "Density+Value (7D)", PALETTE["bluish_green"], "s"),
            ("SemGroup-9D", "SemGroup-9D (mask)", PALETTE["sky_blue"], "^"),
            ("SemGroup-12D", "SemGroup-12D (+PP)", PALETTE["sky_blue"], "^"),
            ("SemGroup-14D", "SemGroup-14D (+Dir)", PALETTE["orange"], "v"),
        ]
        x1 = np.arange(len(sem_items) + 1)
        vals1 = [sem[k]["prc_m"] for k, *_ in sem_items] + [p12_main[("Ours-9D", "P12")]["m2"]]
        errs1 = [sem[k]["prc_s"] for k, *_ in sem_items] + [p12_main[("Ours-9D", "P12")]["s2"]]
        cols1 = [c for _, _, c, _ in sem_items] + [PALETTE["vermillion"]]
        mrks1 = [mk for _, _, _, mk in sem_items] + ["D"]
        lbls1 = [lb for _, lb, _, _ in sem_items] + ["Ours-9D (Compact)"]

        for xi, mu, sd, col, mk in zip(x1, vals1, errs1, cols1, mrks1):
            ax1.errorbar(xi, mu, yerr=sd, fmt=mk, color=col, ecolor=col, elinewidth=1.1, capsize=2.4, markersize=4.6, zorder=3)
            y_off = 1.65 if xi in (4, 6) else 0.30
            ax1.text(xi, mu + sd + y_off, f"{mu:.2f}", ha="center", va="bottom", fontsize=5.8,
                     fontweight="bold" if xi == len(x1) - 1 else "normal")

        v0_p12 = float(p12_main[("V0", "P12")]["m2"])
        ax1.axhline(v0_p12, color="#64748B", linestyle="--", linewidth=0.9, zorder=1)
        sem_handles = [
            plt.Line2D([0], [0], marker="o", color=PALETTE["blue"], linestyle="none", markersize=4.2, label="Density / Timing"),
            plt.Line2D([0], [0], marker="s", color=PALETTE["bluish_green"], linestyle="none", markersize=4.2, label="Value moments"),
            plt.Line2D([0], [0], marker="^", color=PALETTE["sky_blue"], linestyle="none", markersize=4.2, label="9D–12D Mask"),
            plt.Line2D([0], [0], marker="v", color=PALETTE["orange"], linestyle="none", markersize=4.2, label="14D Mask (+Dir)"),
            plt.Line2D([0], [0], marker="D", color=PALETTE["vermillion"], linestyle="none", markersize=4.2, label="Ours-9D"),
            plt.Line2D([0], [0], color="#64748B", linestyle="--", linewidth=0.9, label=f"V0 = {v0_p12:.2f}%"),
        ]
        ax1.legend(
            handles=sem_handles, loc="upper left", ncol=3, fontsize=5.6,
            frameon=True, facecolor="white", edgecolor="#CBD5E1",
            borderpad=0.18, columnspacing=0.40, handletextpad=0.18,
        )

        ax1.set_xticks(x1)
        ax1.set_xticklabels(lbls1, rotation=34, ha="right", fontsize=6.5)
        ax1.set_xlim(-0.6, len(sem_items) + 0.6)
        ax1.set_ylim(43.5, 62.5)
        ax1.set_ylabel("Official 5-Split AUPRC (%)", fontsize=7.4)
        ax1.set_title("(a) Semantic Subsets (Official)", fontsize=7.5, fontweight="bold", loc="left")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)

        # Panel (b): Official-Split Component Variants
        c_items = [
            ("V0 (Branch A)", p12_main[("V0", "P12")]["m2"], p12_main[("V0", "P12")]["s2"], "#64748B", "o"),
            ("9D-MLP-NoGate", mlp_off["Moment-MLP-9D-NoGate"]["m2"], mlp_off["Moment-MLP-9D-NoGate"]["s2"], PALETTE["blue"], "^"),
            ("9D-MLP-Gated", mlp_off["Moment-MLP-9D-Gated"]["m2"], mlp_off["Moment-MLP-9D-Gated"]["s2"], PALETTE["blue"], "^"),
            ("14D-MLP-NoGate", main_res["drop"][(0, "Moment-MLP-NoGate")]["prc_m"], main_res["drop"][(0, "Moment-MLP-NoGate")]["prc_s"], PALETTE["blue"], "^"),
            ("14D-MLP-Gated", main_res["drop"][(0, "Moment-MLP-Gated")]["prc_m"], main_res["drop"][(0, "Moment-MLP-Gated")]["prc_s"], PALETTE["blue"], "^"),
            ("Ours-9D (Default)", p12_main[("Ours-9D", "P12")]["m2"], p12_main[("Ours-9D", "P12")]["s2"], PALETTE["vermillion"], "D"),
        ]
        x2 = np.arange(len(c_items))
        for xi, (lbl, mu, sd, col, mk) in zip(x2, c_items):
            ax2.errorbar(xi, mu, yerr=sd, fmt=mk, color=col, ecolor=col, elinewidth=1.1, capsize=2.4, markersize=4.6, zorder=3)
            y_off = 1.35 if xi in (2, 4) else 0.25
            ax2.text(xi, mu + sd + y_off, f"{mu:.2f}", ha="center", va="bottom", fontsize=5.7,
                     fontweight="bold" if "Default" in lbl else "normal")
        ax2.axhline(v0_p12, color="#64748B", linestyle="--", linewidth=0.9, zorder=1)
        c_handles = [
            plt.Line2D([0], [0], marker="o", color="#64748B", linestyle="none", markersize=4.2, label="V0"),
            plt.Line2D([0], [0], marker="^", color=PALETTE["blue"], linestyle="none", markersize=4.2, label="Moment-MLP"),
            plt.Line2D([0], [0], marker="D", color=PALETTE["vermillion"], linestyle="none", markersize=4.2, label="Ours-9D"),
            plt.Line2D([0], [0], color="#64748B", linestyle="--", linewidth=0.9, label=f"V0 = {v0_p12:.2f}%"),
        ]
        ax2.legend(
            handles=c_handles, loc="upper left", ncol=2, fontsize=6.5,
            frameon=True, facecolor="white", edgecolor="#CBD5E1",
            borderpad=0.22, columnspacing=0.50, handletextpad=0.20,
        )
        ax2.set_xticks(x2)
        ax2.set_xticklabels([c[0] for c in c_items], rotation=34, ha="right", fontsize=6.5)
        ax2.set_xlim(-0.6, len(c_items) - 0.15)
        ax2.set_ylim(43.5, 65.5)
        ax2.set_ylabel("Official 5-Split AUPRC (%)", fontsize=7.4)
        ax2.set_title("(b) Components (Official)", fontsize=7.5, fontweight="bold", loc="left")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)

        # Panel (c): Record-Disjoint 2x2 Norm Grid
        grid_items = [
            ("PreNorm", b1["PreNorm-NoInputLN"]["m2"], b1["PreNorm-NoInputLN"]["m2_std"]),
            ("PreNorm+InLN", b1["PreNorm-InputLN"]["m2"], b1["PreNorm-InputLN"]["m2_std"]),
            ("PostNorm", b1["PostNorm-NoInputLN"]["m2"], b1["PostNorm-NoInputLN"]["m2_std"]),
            ("PostNorm+InLN", b1["PostNorm-InputLN"]["m2"], b1["PostNorm-InputLN"]["m2_std"]),
        ]
        x3 = np.arange(len(grid_items))
        for xi, (lbl, mu, sd) in zip(x3, grid_items):
            ax3.errorbar(xi, mu, yerr=sd, fmt="s", color=PALETTE["sky_blue"], ecolor=PALETTE["sky_blue"],
                         elinewidth=1.1, capsize=2.4, markersize=4.6, zorder=3)
            y_off = 0.90 if xi == 0 else (0.25 if xi in (1, 3) else 0.30)
            ax3.text(xi, mu + sd + y_off, f"{mu:.2f}", ha="center", va="bottom", fontsize=6.0)
        ax3.set_xticks(x3)
        ax3.set_xticklabels([g[0] for g in grid_items], rotation=34, ha="right", fontsize=6.5)
        ax3.set_xlim(-0.65, 3.65)
        ax3.set_ylim(46.5, 61.5)
        ax3.set_ylabel("Disjoint 5-Fold AUPRC (%)", fontsize=7.4)
        ax3.set_title("(c) 2$\\times$2 Norm (Disjoint)", fontsize=7.5, fontweight="bold", loc="left")
        ax3.grid(axis="y", linestyle="--", alpha=0.35)

        fig.get_layout_engine().set(w_pad=5.0 / 72.0, wspace=0.05)
        fig.draw_without_rendering()
        renderer = fig.canvas.get_renderer()
        p2_right = ax2.get_position().x1
        p3_tight_left = ax3.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).x0
        x_sep = 0.5 * (p2_right + p3_tight_left)
        fig.add_artist(plt.Line2D([x_sep, x_sep], [0.06, 0.94], transform=fig.transFigure, color="#94A3B8", linestyle="--", linewidth=1.0))

        rep = save_figure(fig, OUT_DIR / "fig3_p12_ablation", formats=formats, dpi=600)
        plt.close(fig)
        return [rep]


def build_fig4_dropout(main_res: dict[str, Any], mlp_base_res: dict[str, Any], formats: tuple[str, ...] = ("pdf", "png")) -> list[dict[str, Any]]:
    drop = main_res["drop"]
    mlp_off = mlp_base_res["official_p12_mlp_9d"]
    rates = np.array([0, 10, 30, 50], dtype=float)
    # 4 crisp representative variants (all 8 remain tabulated in Table 3)
    series = [
        ("V0", "V0 (Branch A)", PALETTE["blue"], "--", "o", "main"),
        ("Moment-MLP-9D-Gated", "9D-MLP-Gated", "#64748B", "-.", "s", "mlp"),
        ("Ours-14D-Full", "Ours-14D-Full", PALETTE["bluish_green"], ":", "^", "main"),
        ("Ours-9D", "Ours-9D (Default)", PALETTE["vermillion"], "-", "D", "main"),
    ]

    with plt.rc_context(PAPER_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_WIDTH_IN, 2.55), layout="constrained")
        end_vals: dict[str, tuple[float, float]] = {}
        for mkey, lbl, col, ls, mk, src in series:
            if src == "mlp":
                dm = mlp_off[mkey]["dropout"]
                auc_m = np.array([dm[str(int(r))]["m1"] for r in rates], dtype=float)
                auc_s = np.array([dm[str(int(r))]["s1"] for r in rates], dtype=float)
                prc_m = np.array([dm[str(int(r))]["m2"] for r in rates], dtype=float)
                prc_s = np.array([dm[str(int(r))]["s2"] for r in rates], dtype=float)
            else:
                auc_m = np.array([drop[(int(r), mkey)]["auc_m"] for r in rates], dtype=float)
                auc_s = np.array([drop[(int(r), mkey)]["auc_s"] for r in rates], dtype=float)
                prc_m = np.array([drop[(int(r), mkey)]["prc_m"] for r in rates], dtype=float)
                prc_s = np.array([drop[(int(r), mkey)]["prc_s"] for r in rates], dtype=float)
            end_vals[mkey] = (float(auc_m[-1]), float(prc_m[-1]))

            is_default = mkey == "Ours-9D"
            is_v0 = mkey == "V0"
            lw = 2.2 if is_default else (1.7 if is_v0 or mkey == "Ours-14D-Full" else 1.5)
            ms = 4.8 if is_default else 4.1
            zord = 6 if is_default else (4 if is_v0 else 3)

            if is_default or is_v0:
                ax1.fill_between(rates, auc_m - auc_s, auc_m + auc_s, color=col, alpha=0.09, linewidth=0, zorder=1)
                ax2.fill_between(rates, prc_m - prc_s, prc_m + prc_s, color=col, alpha=0.09, linewidth=0, zorder=1)

            ax1.plot(rates, auc_m, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=ms,
                     markeredgecolor="white", markeredgewidth=0.5, label=lbl, zorder=zord)
            ax2.plot(rates, prc_m, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=ms,
                     markeredgecolor="white", markeredgewidth=0.5, label=lbl, zorder=zord)

        # Direct right-edge 50%-dropout margin callouts
        auc_9d, prc_9d = end_vals["Ours-9D"]
        auc_v0, prc_v0 = end_vals["V0"]
        _, prc_14d = end_vals["Ours-14D-Full"]
        ax1.text(51.4, auc_9d + 0.35, f"Ours-9D: {auc_9d:.2f}%\n(+{auc_9d - auc_v0:.2f}% vs. V0)",
                 va="bottom", ha="left", fontsize=6.5, fontweight="bold", color=PALETTE["vermillion"])
        ax1.text(51.4, auc_v0 - 0.35, f"V0: {auc_v0:.2f}%",
                 va="top", ha="left", fontsize=6.5, color=PALETTE["blue"])

        ax2.annotate(
            f"Ours-14D: {prc_14d:.2f}%",
            xy=(50.0, prc_14d), xytext=(53.5, 46.5),
            va="bottom", ha="left", fontsize=6.5, color=PALETTE["bluish_green"],
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6),
        )
        ax2.annotate(
            f"Ours-9D: {prc_9d:.2f}%\n(+{prc_9d - prc_v0:.2f}% vs. V0)",
            xy=(50.0, prc_9d), xytext=(53.5, 40.8),
            va="center", ha="left", fontsize=6.5, fontweight="bold", color=PALETTE["vermillion"],
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6),
        )
        ax2.annotate(
            f"V0: {prc_v0:.2f}%",
            xy=(50.0, prc_v0), xytext=(53.5, 36.2),
            va="center", ha="left", fontsize=6.5, color=PALETTE["blue"],
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6),
        )

        ax1.set_title("(a) Sensor Dropout Robustness: AUROC (%)", fontsize=7.9, fontweight="bold", loc="left")
        ax2.set_title("(b) Sensor Dropout Robustness: AUPRC (%)", fontsize=7.9, fontweight="bold", loc="left")
        ax1.set_ylabel("AUROC (%)", fontsize=7.6)
        ax2.set_ylabel("AUPRC (%)", fontsize=7.6)
        ax1.set_ylim(74.8, 88.8)
        ax2.set_ylim(33.0, 59.5)
        for ax in (ax1, ax2):
            ax.set_xlabel("Sensors Dropped Without Replacement (%)", fontsize=7.4)
            ax.set_xlim(-3.5, 76.5)
            ax.set_xticks(rates)
            ax.set_xticklabels(["0%", "10%", "30%", "50%"], fontsize=7.2)
            ax.grid(True, linestyle="--", alpha=0.35)

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False,
                   fontsize=6.8, columnspacing=1.2, handletextpad=0.45)

        rep = save_figure(fig, OUT_DIR / "fig4_dropout_robustness", formats=formats, dpi=600)
        plt.close(fig)
        return [rep]


def build_fig5_loso_and_occlusion(official: dict[str, dict[str, dict[str, Any]]], supp_res: dict[str, Any], formats: tuple[str, ...] = ("pdf", "png")) -> list[dict[str, Any]]:
    loso_models = [
        ("mTAND", "mTAND (Official)"),
        ("Hi-Patch", "Hi-Patch (Official)"),
        ("V0", "V0 (Branch A)"),
        ("SeFT", "SeFT (Official)"),
        ("Warpformer", "Warpformer (Official)"),
        ("Raindrop_v2", "Raindrop v2 (Official)"),
        ("Ours-9D", "Ours-9D"),
        ("Ours-14D-NoGate", "Ours-14D-NoGate"),
        ("Ours-14D", "Ours-14D"),
    ]
    top_chans = supp_res["blocks"]["block5_occlusion_5fold"]["top12_channels"][:10]
    with plt.rc_context(PAPER_RC):
        fig = plt.figure(figsize=(FIG_WIDTH_IN, 4.15), layout="constrained")
        gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1.22, 3.6], wspace=0.06, hspace=0.34)

        ax_loso = fig.add_subplot(gs[:, 0])
        ax_gcs = fig.add_subplot(gs[0, 1])
        ax_rest = fig.add_subplot(gs[1, 1])

        # --- Panel (a): 8-Fold LOSO PAM with subject dots positioned cleanly below each Mean +/- SD bar ---
        y_l = np.arange(len(loso_models))[::-1]
        dot_offsets = np.linspace(-0.32, -0.14, 8)
        for yi, (mk, lbl) in zip(y_l, loso_models):
            entry = official["PAM-LOSO"][mk]
            raw = np.sort(np.array(entry["raw1"], dtype=float))
            mu, sd = entry["m1"], entry["s1"]
            is_9d = mk == "Ours-9D"
            is_14d = mk.startswith("Ours-14D")
            col = PALETTE["vermillion"] if is_9d else (PALETTE["bluish_green"] if is_14d else PALETTE["blue"])
            m_sym = "D" if is_9d else ("s" if is_14d else "o")
            ax_loso.scatter(raw, np.full_like(raw, yi, dtype=float) + dot_offsets, s=12, alpha=0.65,
                            color=col, edgecolors="white", linewidths=0.35, zorder=2)
            ax_loso.errorbar(mu, yi, xerr=sd, fmt=m_sym, color="#111827",
                             mfc=col, mec="#111827", mew=0.8, ecolor="#111827", elinewidth=1.2,
                             capsize=2.8, markersize=4.8, zorder=4)
            ax_loso.text(120.5, yi, f"{mu:.2f}", va="center", ha="right", fontsize=6.5,
                         fontweight="bold" if mk == "Ours-14D" else "normal", color="#111827")

        ax_loso.text(120.5, len(loso_models) - 0.35, "Mean (%)", va="center", ha="right",
                     fontsize=6.5, fontweight="bold", color="#475569")
        ax_loso.set_yticks(y_l)
        ax_loso.set_yticklabels([x[1] for x in loso_models], fontsize=6.9)
        ax_loso.set_xlim(28, 122)
        ax_loso.set_xticks([30, 40, 50, 60, 70, 80, 90, 100])
        ax_loso.spines["bottom"].set_bounds(30, 100)
        ax_loso.set_ylim(-0.70, len(loso_models) - 0.10)
        ax_loso.set_xlabel("LOSO Accuracy (%)", fontsize=7.5)
        ax_loso.set_title("(a) 8-Fold LOSO PAM (Subjects + Mean$\\pm$SD)", fontsize=7.4, fontweight="bold", loc="left")
        ax_loso.grid(axis="x", linestyle="--", alpha=0.35)

        # --- Panel (b): 5-Fold Record-Disjoint P12 Occlusion (Missingness-Aware vs Value-Only) ---
        c_ma = PALETTE["vermillion"]
        c_vo = PALETTE["blue"]
        h = 0.34

        # Top mini-axis: GCS (* marks 95% CI > 0)
        gcs = top_chans[0]
        gcs_sig = "*" if gcs["missingness_aware_ci"][0] > 0 else ""
        ax_gcs.errorbar(gcs["missingness_aware_mean"], 0 + h / 2, xerr=gcs["missingness_aware_std"],
                        fmt="s", color=c_ma, capsize=2.5, markersize=4.8, elinewidth=1.1, label="Missingness-Aware (X=0, M=0)")
        ax_gcs.errorbar(gcs["value_only_mean"], 0 - h / 2, xerr=gcs["value_only_std"],
                        fmt="o", color=c_vo, capsize=2.5, markersize=4.4, elinewidth=1.1, label="Value-Only (X=0, M=1)")
        ax_gcs.set_yticks([0])
        ax_gcs.set_yticklabels([f"GCS{gcs_sig} (Neuro)"], fontsize=7.0, fontweight="bold")
        ax_gcs.set_ylim(-0.62, 0.96)
        ax_gcs.set_xlim(7.5, 13.5)
        ax_gcs.tick_params(axis="x", labelsize=6.5, pad=1)
        ax_gcs.set_xlabel("GCS scale (7.5–13.5%, separate upper axis)", fontsize=6.5, labelpad=1.5)
        ax_gcs.grid(axis="x", linestyle="--", alpha=0.35)
        ax_gcs.set_title("(b) P12 Occlusion ($\\Delta$AUPRC %, * 95% CI > 0)", fontsize=7.4, fontweight="bold", loc="left", pad=8)
        ax_gcs.text(gcs["missingness_aware_mean"], 0.34, f"+{gcs['missingness_aware_mean']:.2f}$\\pm${gcs['missingness_aware_std']:.2f}%",
                    ha="center", va="bottom", fontsize=6.5, color=c_ma)

        # Bottom axis: Ranks 2-10
        rest = top_chans[1:]
        meta_map = {
            "Urine": ("Urine", "Renal"),
            "BUN": ("BUN", "Renal"),
            "Temp": ("Temp", "Vital"),
            "RespRate": ("RespRate", "Resp"),
            "FiO2": (r"FiO$_2$", "Resp"),
            "Lactate": ("Lactate", "Perf."),
            "HR": ("HR", "Cardio"),
            "Creatinine": ("Creatinine", "Renal"),
            "Bilirubin": ("Bilirubin", "Liver"),
            "HCT": ("HCT", "Blood"),
            "NIDiasABP": ("NIDiasABP", "Cardio"),
        }
        yr = np.arange(len(rest))[::-1]
        y_labels_rest = []
        for yi, ch in zip(yr, rest):
            ma_m, ma_s = ch["missingness_aware_mean"], ch["missingness_aware_std"]
            vo_m, vo_s = ch["value_only_mean"], ch["value_only_std"]
            sig = "*" if ch["missingness_aware_ci"][0] > 0 else ""
            disp, dom = meta_map.get(ch["channel"], (ch["channel"], ""))
            y_labels_rest.append(f"{disp}{sig} ({dom})" if dom else f"{disp}{sig}")
            ax_rest.errorbar(ma_m, yi + h / 2, xerr=ma_s, fmt="s", color=c_ma, capsize=2.2, markersize=4.3, elinewidth=1.0)
            ax_rest.errorbar(vo_m, yi - h / 2, xerr=vo_s, fmt="o", color=c_vo, capsize=2.2, markersize=4.0, elinewidth=1.0)
            # Highlight RespRate divergence cleanly to the right of its error cap
            if ch["channel"] == "RespRate":
                ax_rest.text(ma_m + ma_s + 0.08, yi + h / 2, f"+{ma_m:.2f} vs +{vo_m:.2f}%",
                             va="center", ha="left", fontsize=6.5, fontweight="bold", color=c_ma)

        ax_rest.axvline(0.0, color="#64748B", linestyle=":", linewidth=0.9)
        ax_rest.set_yticks(yr)
        ax_rest.set_yticklabels(y_labels_rest, fontsize=6.9)
        ax_rest.set_ylim(-0.75, len(rest) - 0.45)
        ax_rest.set_xlim(-0.55, 2.65)
        ax_rest.set_xlabel(r"$\Delta$AUPRC Drop on Channel Occlusion (%)", fontsize=7.5)
        ax_rest.grid(axis="x", linestyle="--", alpha=0.35)
        h_leg, l_leg = ax_gcs.get_legend_handles_labels()
        ax_rest.legend(
            h_leg, l_leg, loc="upper center", bbox_to_anchor=(0.45, -0.20),
            ncol=2, fontsize=6.4, frameon=True, facecolor="white", edgecolor="#CBD5E1",
            borderpad=0.28, columnspacing=0.65, handletextpad=0.30,
        )

        fig.draw_without_rendering()
        renderer = fig.canvas.get_renderer()
        g_bot = ax_gcs.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).y0
        r_pos = ax_rest.get_position()
        y_brk = 0.5 * (g_bot + r_pos.y1)
        fig.add_artist(plt.Line2D([r_pos.x0, r_pos.x1], [y_brk, y_brk], transform=fig.transFigure, color="#94A3B8", linestyle="--", linewidth=0.9))
        fig.text(
            0.5 * (r_pos.x0 + r_pos.x1), y_brk, " scale break ",
            ha="center", va="center", fontsize=6.0, color="#475569",
            bbox=dict(boxstyle="square,pad=0.10", facecolor="white", edgecolor="none"),
        )

        rep = save_figure(fig, OUT_DIR / "fig5_loso_and_occlusion", formats=formats, dpi=600)
        plt.close(fig)
        return [rep]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication figures from ./results/ logs.")
    parser.add_argument("--eps", action="store_true", help="Also export EPS files alongside PDF and 600-DPI PNG.")
    args = parser.parse_args()
    formats = ("pdf", "eps", "png") if args.eps else ("pdf", "png")

    main_res = parse_main_log(MAIN_LOG)
    disjoint_res = json.loads(DISJOINT_JSON.read_text(encoding="utf-8"))
    supp_res = json.loads(SUPP_JSON.read_text(encoding="utf-8"))
    mlp_base_res = json.loads(MLP_BASELINES_JSON.read_text(encoding="utf-8"))
    cal_res = json.loads(CAL_JSON.read_text(encoding="utf-8"))
    official = load_official_benchmarks(main_res, disjoint_res, cal_res)

    reports = []
    reports.extend(build_fig1_architecture())
    reports.extend(build_fig2_benchmarks(official, formats=formats))
    reports.extend(build_fig3_ablation(main_res, cal_res, mlp_base_res, formats=formats))
    reports.extend(build_fig4_dropout(main_res, mlp_base_res, formats=formats))
    reports.extend(build_fig5_loso_and_occlusion(official, supp_res, formats=formats))

    print("Generated vector figures:", len(reports))
    for r in reports:
        print(" ->", r.get("base_path") or r)


if __name__ == "__main__":
    main()
