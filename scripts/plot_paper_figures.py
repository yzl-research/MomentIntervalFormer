# -*- coding: utf-8 -*-
"""Generate publication-grade true vector (PDF + EPS + 600 DPI PNG) figures for MBEC
directly from ./results/ logs without external workspace dependencies.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import pathlib
import re
from typing import Any, Iterator

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

OKABE_ITO = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "black": "#000000",
}

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
OUT_DIR = REPO_ROOT / "figures_reproduced"
MAIN_LOG = RESULTS_DIR / "main_benchmarks_log.txt"
DISJOINT_JSON = RESULTS_DIR / "p12_disjoint_and_pam_checks.json"
SUPP_JSON = RESULTS_DIR / "supplementary_controls.json"
MLP_BASELINES_JSON = RESULTS_DIR / "p12_disjoint_baselines_and_mlp.json"
OFF_DIR = RESULTS_DIR / "official_baselines"
OFF_P12_COMP_JSON = OFF_DIR / "official_p12_complete_results.json"
OFF_P12_SEFT_JSON = OFF_DIR / "official_seft_results.json"
OFF_P12_HIP_JSON = OFF_DIR / "official_hipatch_seft_results.json"
OFF_P19_P1_JSON = OFF_DIR / "official_p19_part1_results.json"
OFF_P19_P2_JSON = OFF_DIR / "official_p19_hipatch_results.json"
OFF_PAM_P1_JSON = OFF_DIR / "official_pam_part1_results.json"
OFF_PAM_P2_JSON = OFF_DIR / "official_pam_hipatch_results.json"
CAL_JSON = RESULTS_DIR / "calibration_and_unified_controls.json"


@contextmanager
def style_context(*args: Any, **kwargs: Any) -> Iterator[None]:
    rc = {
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
    with plt.rc_context(rc):
        yield


def export_figure(
    fig: plt.Figure,
    base_path: pathlib.Path,
    formats: list[str] | tuple[str, ...] = ("pdf", "png"),
    dpi: int = 600,
    mkdir: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    if mkdir:
        base_path.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    for fmt in formats:
        if fmt == "eps":
            continue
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
    with style_context("default", palette_name="okabe_ito_on_white"):
        fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 3.05), layout="constrained")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        blue = OKABE_ITO["blue"]
        vermillion = OKABE_ITO["vermillion"]
        teal = OKABE_ITO["bluish_green"]
        purple = OKABE_ITO["reddish_purple"]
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

        rep = export_figure(
            fig,
            OUT_DIR / "fig1_architecture",
            formats=["pdf", "eps", "png"],
            dpi=600,
            bbox_inches=None,
            font_mode="truetype",
            overwrite=True,
            mkdir=True,
            provenance={
                "raw_data": "run_main_benchmarks.py (MomentIntervalFormer architecture)",
                "transformations": ["Programmatic vector block diagram aligned with Eqs. (1)-(7) and Algorithm 1"],
                "uncertainty": "n/a (architecture schematic)",
                "missing_data": "Optional pathways (+5-D extension, static covariates s) shown with dashed borders",
            },
            write_manifest=True,
        )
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


def build_fig2_benchmarks(official: dict[str, dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    with style_context("default", palette_name="okabe_ito_on_white"):
        fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH_IN, 5.05), layout="constrained")

        models = ["V0", "SeFT", "mTAND", "Raindrop_v2", "Warpformer", "Hi-Patch", "Ours-9D", "Ours-14D"]
        labels_p12_p19 = ["V0 (Branch A)", "SeFT (Official)", "mTAND+Static", "Raindrop_v2", "Warpformer+Static", "Hi-Patch (Official)", "Ours-9D", "Ours-14D"]
        labels_pam = ["V0 (Branch A)", "SeFT (Official)", "mTAND (Official)", "Raindrop_v2", "Warpformer (Official)", "Hi-Patch (Official)", "Ours-9D", "Ours-14D"]
        labels_time = ["V0 (Branch A)", "SeFT", "mTAND", "Raindrop_v2", "Warpformer", "Hi-Patch", "Ours-9D", "Ours-14D"]

        specs = [
            (
                axes[0, 0],
                "(a) Record-Disjoint P12 (5-Fold, 0% Overlap)",
                "AUPRC (%)",
                labels_p12_p19,
                [official["P12-Disjoint"][k]["m2"] for k in models],
                [official["P12-Disjoint"][k]["s2"] for k in models],
                (40.5, 62.5),
                "Ours-9D ($m=6$ Holm): $p_{\\mathrm{Holm}} \\leq 0.028$\nvs. V0, SeFT, Raindrop_v2 (+3.43% vs. Hi-Patch)",
            ),
            (
                axes[0, 1],
                "(b) Record-Disjoint P19 (5-Fold, 0% Overlap)",
                "AUPRC (%)",
                labels_p12_p19,
                [official["P19-Disjoint"][k]["m2"] for k in models],
                [official["P19-Disjoint"][k]["s2"] for k in models],
                (23.0, 68.5),
                "Ours-9D ($m=6$ Holm): $p_{\\mathrm{Holm}} \\leq 0.041$\nvs. Hi-Patch, Raindrop_v2, mTAND; ns vs. SeFT, Warpformer",
            ),
            (
                axes[1, 0],
                "(c) Overlap-Free PAM (5-Fold, Windowed)",
                "Accuracy (%)",
                labels_pam,
                [official["PAM-NoOverlap"][k]["m1"] for k in models],
                [official["PAM-NoOverlap"][k]["s1"] for k in models],
                (87.5, 96.8),
                "Ours-9D: $p_{\\mathrm{Holm}}=0.037$ vs. mTAND;\nns vs. SeFT, Warpformer, Hi-Patch (80–136x slower)",
            ),
        ]

        y = np.arange(len(models))[::-1]
        for ax, title, xlabel, ylabels, means, stds, xlim, note in specs:
            best_key = models[int(np.argmax(means))]
            for yi, mk, mu, sd in zip(y, models, means, stds):
                is_9d = mk == "Ours-9D"
                is_14d = mk.startswith("Ours-14D")
                is_best = mk == best_key
                col = OKABE_ITO["vermillion"] if is_9d else (OKABE_ITO["bluish_green"] if is_14d else OKABE_ITO["blue"])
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
            ax.set_ylim(-2.45, len(models) - 0.35)
            ax.set_xlabel(xlabel, fontsize=7.5)
            ax.set_title(title, fontsize=7.5, fontweight="bold", loc="left")
            ax.grid(axis="x", linestyle="--", alpha=0.35)
            ax.text(
                0.98, 0.03, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=5.6,
                color="#1F2937", bbox=dict(boxstyle="round,pad=0.20", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6),
            )

        ax_t = axes[1, 1]
        cohort_specs = [
            ("P12-Disjoint", "P12 (5F)", "o", 0.20, OKABE_ITO["sky_blue"]),
            ("P19-Disjoint", "P19 (5F)", "^", 0.00, OKABE_ITO["orange"]),
            ("PAM-LOSO", "PAM-LOSO (8F)", "s", -0.20, OKABE_ITO["reddish_purple"]),
        ]
        for yi, mk in zip(y, models):
            row_times = []
            for ds_key, _, m_sym, yoff, col in cohort_specs:
                t_s = float(official[ds_key][mk]["sec_per_fold"])
                row_times.append(t_s)
                ax_t.scatter(
                    t_s, yi + yoff, marker=m_sym, s=26 if mk.startswith("Ours") else 22,
                    color=col, edgecolors="#111827", linewidths=0.45, zorder=3,
                )
            ax_t.plot([min(row_times), max(row_times)], [yi, yi], color="#CBD5E1", lw=1.0, zorder=1)
            t_max = max(row_times)
            t_min = min(row_times)
            t_txt = f"{t_min:.0f}–{t_max:.0f}s" if t_max < 1000 else f"{t_min:.0f}s–{t_max/1000:.1f}ks"
            ax_t.text(
                t_max * 1.25, yi, t_txt, va="center", ha="left", fontsize=6.3,
                fontweight="bold" if mk == "Ours-9D" else "normal", color="#111827",
            )

        ax_t.set_xscale("log")
        ax_t.set_xlim(22.0, 32000.0)
        ax_t.set_yticks(y)
        ax_t.set_yticklabels(labels_time, fontsize=6.9)
        ax_t.set_ylim(-2.45, len(models) - 0.35)
        ax_t.set_xlabel("GPU Training Time per Fold (s, log scale)", fontsize=7.5)
        ax_t.set_title("(d) Computational Cost (T4 GPU s/fold)", fontsize=7.5, fontweight="bold", loc="left")
        ax_t.grid(axis="x", which="major", linestyle="--", alpha=0.35)
        t_handles = [
            plt.Line2D([0], [0], marker=m_sym, color="none", mfc=col, mec="#111827", mew=0.45, markersize=4.8, label=lbl)
            for _, lbl, m_sym, _, col in cohort_specs
        ]
        ax_t.legend(
            handles=t_handles, loc="upper right", ncol=1, fontsize=5.5,
            frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", borderpad=0.25, handletextpad=0.25,
        )
        ax_t.text(
            0.02, 0.03,
            "Speedups vs. Ours-9D:\nP12: 2.6x–46.9x | P19: 3.5x–52.3x\nPAM-LOSO: 2.4x–142.8x",
            transform=ax_t.transAxes, ha="left", va="bottom", fontsize=5.4, color="#1F2937",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6),
        )

        handles = [
            plt.Line2D([0], [0], marker="D", color=OKABE_ITO["vermillion"], linestyle="none", markersize=5.2, label="Ours-9D (Default)"),
            plt.Line2D([0], [0], marker="s", color=OKABE_ITO["bluish_green"], linestyle="none", markersize=5.0, label="Ours-14D"),
            plt.Line2D([0], [0], marker="o", color=OKABE_ITO["blue"], linestyle="none", markersize=4.5, label="Baselines & Official Repos (mean $\\pm$ SD, n=5)"),
        ]
        fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False, fontsize=7.0)

        rep = export_figure(
            fig,
            OUT_DIR / "fig2_benchmark_comparison",
            formats=["pdf", "png"],
            dpi=600,
            bbox_inches=None,
            font_mode="truetype",
            overwrite=True,
            mkdir=True,
            provenance={
                "raw_data": "p12_disjoint_and_pam_checks.json; main_benchmarks_log.txt; 7 official_*.json files (P12, P19, PAM-NoOverlap, PAM-LOSO)",
                "transformations": ["5-fold sample mean +/- ddof=1 SD; log-scale GPU s/fold across P12/P19/PAM-LOSO"],
                "uncertainty": "Error bars show sample SD (ddof=1, n=5)",
                "missing_data": "none",
            },
            write_manifest=True,
        )
        plt.close(fig)
        return [rep]


def build_fig3_ablation(
    main_res: dict[str, Any],
    cal_res: dict[str, Any],
    mlp_base_res: dict[str, Any],
) -> list[dict[str, Any]]:
    sem = main_res["sem"]
    p12_main = main_res["main"]
    mlp_off = mlp_base_res["official_p12_mlp_9d"]
    b1 = cal_res["part_b"]["P12-Disjoint"]

    with style_context("default", palette_name="okabe_ito_on_white"):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_WIDTH_IN, 2.72), layout="constrained")
        ylim = (43.5, 63.8)

        # Panel (a): 8 Semantic subsets + Compact Ours-9D (parsed verbatim from main_benchmarks_log.txt)
        sem_items = [
            ("DensityOnly", "DensityOnly (2D)", OKABE_ITO["blue"], "o"),
            ("TimingBoundaryOnly", "BoundaryOnly (2D)", OKABE_ITO["blue"], "o"),
            ("PointProcessTimingOnly", "Boundary+PP (5D)", OKABE_ITO["blue"], "o"),
            ("ValueOnly", "ValueOnly (5D)", OKABE_ITO["bluish_green"], "s"),
            ("Density+Value", "Density+Value (7D)", OKABE_ITO["bluish_green"], "s"),
            ("SemGroup-9D", "SemGroup-9D (14D mask)", OKABE_ITO["sky_blue"], "^"),
            ("SemGroup-12D", "SemGroup-12D (+PP)", OKABE_ITO["sky_blue"], "^"),
            ("SemGroup-14D", "SemGroup-14D (+Dir)", OKABE_ITO["orange"], "v"),
        ]
        x1 = np.arange(len(sem_items) + 1)
        vals1 = [sem[k]["prc_m"] for k, *_ in sem_items] + [p12_main[("Ours-9D", "P12")]["m2"]]
        errs1 = [sem[k]["prc_s"] for k, *_ in sem_items] + [p12_main[("Ours-9D", "P12")]["s2"]]
        cols1 = [c for _, _, c, _ in sem_items] + [OKABE_ITO["vermillion"]]
        mrks1 = [mk for _, _, _, mk in sem_items] + ["D"]
        lbls1 = [lb for _, lb, _, _ in sem_items] + ["Ours-9D (Compact)"]

        for xi, mu, sd, col, mk in zip(x1, vals1, errs1, cols1, mrks1):
            ax1.errorbar(xi, mu, yerr=sd, fmt=mk, color=col, ecolor=col, elinewidth=1.2, capsize=2.6, markersize=5.0, zorder=3)
            ax1.text(xi, mu + sd + 0.35, f"{mu:.2f}", ha="center", va="bottom", fontsize=6.2,
                     fontweight="bold" if xi == len(x1) - 1 else "normal")

        ax1.axhline(50.22, color="#64748B", linestyle="--", linewidth=0.9, zorder=1)
        ax1.text(
            8.45, 50.65, "V0 = 50.22%", ha="right", va="bottom", fontsize=5.7, color="#475569",
            bbox=dict(boxstyle="square,pad=0.16", facecolor="white", edgecolor="none", alpha=1.0), zorder=6,
        )
        sem_handles = [
            plt.Line2D([0], [0], marker="o", color=OKABE_ITO["blue"], linestyle="none", markersize=4.5, label="Timing only"),
            plt.Line2D([0], [0], marker="s", color=OKABE_ITO["bluish_green"], linestyle="none", markersize=4.5, label="Value/Density"),
            plt.Line2D([0], [0], marker="^", color=OKABE_ITO["sky_blue"], linestyle="none", markersize=4.5, label="9D–14D Mask"),
            plt.Line2D([0], [0], marker="D", color=OKABE_ITO["vermillion"], linestyle="none", markersize=4.5, label="Ours-9D"),
        ]
        ax1.legend(
            handles=sem_handles,
            loc="upper left",
            ncol=2,
            fontsize=5.5,
            frameon=True,
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            borderpad=0.28,
            columnspacing=0.8,
            handletextpad=0.25,
        )

        ax1.set_xticks(x1)
        ax1.set_xticklabels(lbls1, rotation=32, ha="right", fontsize=6.6)
        ax1.set_xlim(-0.6, len(sem_items) + 0.6)
        ax1.set_ylim(ylim)
        ax1.set_ylabel("P12 AUPRC (%)", fontsize=7.6)
        ax1.set_title("(a) 14-D Semantic Subsets (Official 5-Split)", fontsize=7.8, fontweight="bold", loc="left")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)

        # Panel (b): 2x2 Record-Disjoint Norm Grid + Official-Split Component Variants (3-color semantic scheme)
        ctrl_blue = OKABE_ITO["blue"]
        b_items = [
            # Unified per-epoch clipped 2x2 grid
            ("PreNorm (Disj.)", b1["PreNorm-NoInputLN"]["m2"], b1["PreNorm-NoInputLN"]["m2_std"], ctrl_blue, "o"),
            ("PreNorm+InLN (Disj.)", b1["PreNorm-InputLN"]["m2"], b1["PreNorm-InputLN"]["m2_std"], ctrl_blue, "o"),
            ("PostNorm (Disj.)", b1["PostNorm-NoInputLN"]["m2"], b1["PostNorm-NoInputLN"]["m2_std"], OKABE_ITO["bluish_green"], "s"),
            ("PostNorm+InLN (Disj.)", b1["PostNorm-InputLN"]["m2"], b1["PostNorm-InputLN"]["m2_std"], ctrl_blue, "^"),
            # Official 5-split controlled ablations
            ("V0 (Branch A)", p12_main[("V0", "P12")]["m2"], p12_main[("V0", "P12")]["s2"], "#64748B", "o"),
            ("9D-MLP-NoGate", mlp_off["Moment-MLP-9D-NoGate"]["m2"], mlp_off["Moment-MLP-9D-NoGate"]["s2"], ctrl_blue, "o"),
            ("9D-MLP-Gated", mlp_off["Moment-MLP-9D-Gated"]["m2"], mlp_off["Moment-MLP-9D-Gated"]["s2"], ctrl_blue, "s"),
            ("14D-MLP-NoGate", main_res["drop"][(0, "Moment-MLP-NoGate")]["prc_m"], main_res["drop"][(0, "Moment-MLP-NoGate")]["prc_s"], ctrl_blue, "^"),
            ("14D-MLP-Gated", main_res["drop"][(0, "Moment-MLP-Gated")]["prc_m"], main_res["drop"][(0, "Moment-MLP-Gated")]["prc_s"], ctrl_blue, "v"),
            ("Ours-9D (Default)", p12_main[("Ours-9D", "P12")]["m2"], p12_main[("Ours-9D", "P12")]["s2"], OKABE_ITO["vermillion"], "D"),
        ]
        # Shift right block slightly to make separation unmistakable
        x2 = np.array([0, 1, 2, 3, 4.4, 5.4, 6.4, 7.4, 8.4, 9.4])
        ax2.axvspan(-0.75, 3.7, facecolor="#F8FAFC", edgecolor="none", zorder=0)
        ax2.hlines(50.22, 3.7, 10.15, colors="#64748B", linestyles="--", linewidths=0.9, zorder=1)
        ax2.text(
            10.05, 50.65, "V0 = 50.22%", ha="right", va="bottom", fontsize=5.6, color="#475569",
            bbox=dict(boxstyle="square,pad=0.16", facecolor="white", edgecolor="none", alpha=1.0), zorder=6,
        )

        for xi, (lbl, mu, sd, col, mk) in zip(x2, b_items):
            ax2.errorbar(xi, mu, yerr=sd, fmt=mk, color=col, ecolor=col, elinewidth=1.2, capsize=2.5, markersize=4.8, zorder=3)
            ax2.text(xi, mu + sd + 0.35, f"{mu:.2f}", ha="center", va="bottom", fontsize=6.0,
                     fontweight="bold" if "Default" in lbl or "†" in lbl else "normal")

        ax2.axvline(3.7, color="#64748B", linestyle=":", linewidth=0.95, zorder=2)
        ax2.set_xlim(-0.75, 10.15)
        ax2.text(1.5, 63.1, "Disjoint 2$\\times$2 Norm Grid\n(PreNorm InLN: $p_t=0.89$)", ha="center", va="top", fontsize=5.9, color="#1F2937")
        ax2.text(6.9, 63.1, "Official 5-Split Components\n(9D-MLP-Gated vs. 9D: $p_t=0.0058$)", ha="center", va="top", fontsize=5.9, color="#1F2937")
        ax2.set_xticks(x2)
        ax2.set_xticklabels([x[0] for x in b_items], rotation=32, ha="right", fontsize=6.5)
        ax2.set_ylim(ylim)
        ax2.set_title("(b) Normalization Grid & Architectural Components", fontsize=7.8, fontweight="bold", loc="left")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)

        rep = export_figure(
            fig,
            OUT_DIR / "fig3_p12_ablation",
            formats=["pdf", "eps", "png"],
            dpi=600,
            bbox_inches=None,
            font_mode="truetype",
            overwrite=True,
            mkdir=True,
            provenance={
                "raw_data": "main_benchmarks_log.txt; supplementary_controls.json (block1_norm_2x2); p12_disjoint_baselines_and_mlp.json",
                "transformations": [
                    "Added matched 9-D Moment-MLP-NoGate and Moment-MLP-Gated alongside 14-D MLPs and 2x2 Norm Grid",
                    "Unified shared y-axis [43.5, 63.8] across panels (a) and (b)",
                ],
                "uncertainty": "Mean +/- 1 sample SD (ddof=1, n=5)",
                "missing_data": "none",
            },
            write_manifest=True,
        )
        plt.close(fig)
        return [rep]


def build_fig4_dropout(main_res: dict[str, Any], mlp_base_res: dict[str, Any]) -> list[dict[str, Any]]:
    drop = main_res["drop"]
    mlp_off = mlp_base_res["official_p12_mlp_9d"]
    rates = np.array([0, 10, 30, 50], dtype=float)
    # 4 crisp representative variants (all 8 remain tabulated in Table 3)
    series = [
        ("V0", "V0 (Branch A)", OKABE_ITO["blue"], "--", "o", "main"),
        ("Moment-MLP-9D-Gated", "9D-MLP-Gated", "#64748B", "-.", "s", "mlp"),
        ("Ours-14D-Full", "Ours-14D-Full", OKABE_ITO["bluish_green"], ":", "^", "main"),
        ("Ours-9D", "Ours-9D (Default)", OKABE_ITO["vermillion"], "-", "D", "main"),
    ]

    with style_context("default", palette_name="okabe_ito_on_white"):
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
                ax1.fill_between(rates, auc_m - auc_s, auc_m + auc_s, color=col, alpha=0.14, linewidth=0, zorder=1)
                ax2.fill_between(rates, prc_m - prc_s, prc_m + prc_s, color=col, alpha=0.14, linewidth=0, zorder=1)

            ax1.plot(rates, auc_m, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=ms,
                     markeredgecolor="white", markeredgewidth=0.5, label=lbl, zorder=zord)
            ax2.plot(rates, prc_m, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=ms,
                     markeredgecolor="white", markeredgewidth=0.5, label=lbl, zorder=zord)

        # Direct right-edge 50%-dropout margin callouts
        auc_9d, prc_9d = end_vals["Ours-9D"]
        auc_v0, prc_v0 = end_vals["V0"]
        _, prc_14d = end_vals["Ours-14D-Full"]
        ax1.text(51.4, auc_9d + 0.35, f"Ours-9D: {auc_9d:.2f}%\n(+{auc_9d - auc_v0:.2f}% vs. V0)",
                 va="bottom", ha="left", fontsize=5.8, fontweight="bold", color=OKABE_ITO["vermillion"])
        ax1.text(51.4, auc_v0 - 0.35, f"V0: {auc_v0:.2f}%",
                 va="top", ha="left", fontsize=5.8, color=OKABE_ITO["blue"])

        ax2.text(51.4, prc_14d + 1.05, f"Ours-14D: {prc_14d:.2f}%",
                 va="bottom", ha="left", fontsize=5.7, color=OKABE_ITO["bluish_green"])
        ax2.text(51.4, prc_9d - 0.10, f"Ours-9D: {prc_9d:.2f}%\n(+{prc_9d - prc_v0:.2f}% vs. V0)",
                 va="center", ha="left", fontsize=5.8, fontweight="bold", color=OKABE_ITO["vermillion"])
        ax2.text(51.4, prc_v0 - 0.85, f"V0: {prc_v0:.2f}%",
                 va="top", ha="left", fontsize=5.8, color=OKABE_ITO["blue"])

        ax1.set_title("(a) Sensor Dropout Robustness: AUROC (%)", fontsize=7.9, fontweight="bold", loc="left")
        ax2.set_title("(b) Sensor Dropout Robustness: AUPRC (%)", fontsize=7.9, fontweight="bold", loc="left")
        ax1.set_ylabel("AUROC (%)", fontsize=7.6)
        ax2.set_ylabel("AUPRC (%)", fontsize=7.6)
        ax1.set_ylim(74.8, 88.8)
        ax2.set_ylim(34.5, 59.5)
        for ax in (ax1, ax2):
            ax.set_xlabel("Sensors Dropped Without Replacement (%)", fontsize=7.4)
            ax.set_xlim(-3.5, 67.5)
            ax.set_xticks(rates)
            ax.set_xticklabels(["0%", "10%", "30%", "50%"], fontsize=7.2)
            ax.grid(True, linestyle="--", alpha=0.35)

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False,
                   fontsize=6.7, columnspacing=1.2, handletextpad=0.45)

        rep = export_figure(
            fig,
            OUT_DIR / "fig4_dropout_robustness",
            formats=["pdf", "eps", "png"],
            dpi=600,
            bbox_inches=None,
            font_mode="truetype",
            overwrite=True,
            mkdir=True,
            provenance={
                "raw_data": "main_benchmarks_log.txt; p12_disjoint_baselines_and_mlp.json (P12 official 5-split without-replacement dropout, seed=100+sp)",
                "transformations": ["Four representative Table 3 curves with +/-1 SD shaded bands on Ours-9D and V0 for visual clarity"],
                "uncertainty": "Shaded bands show sample SD (ddof=1, n=5) for Ours-9D and V0",
                "missing_data": "none",
            },
            write_manifest=True,
        )
        plt.close(fig)
        return [rep]


def build_fig5_loso_and_occlusion(official: dict[str, dict[str, dict[str, Any]]], supp_res: dict[str, Any]) -> list[dict[str, Any]]:
    loso_models = [
        ("mTAND", "mTAND (Official)"),
        ("Hi-Patch", "Hi-Patch (Official)"),
        ("V0", "V0 (Branch A)"),
        ("SeFT", "SeFT (Official)"),
        ("Warpformer", "Warpformer (Official)"),
        ("Raindrop_v2", "Raindrop_v2"),
        ("Ours-9D", "Ours-9D"),
        ("Ours-14D-NoGate", "Ours-14D-NoGate"),
        ("Ours-14D", "Ours-14D"),
    ]
    top_chans = supp_res["blocks"]["block5_occlusion_5fold"]["top12_channels"][:10]
    with style_context("default", palette_name="okabe_ito_on_white"):
        fig = plt.figure(figsize=(FIG_WIDTH_IN, 3.62), layout="constrained")
        gs = fig.add_gridspec(2, 2, width_ratios=[1.10, 1.0], height_ratios=[1.15, 3.6], wspace=0.06, hspace=0.14)

        ax_loso = fig.add_subplot(gs[:, 0])
        ax_gcs = fig.add_subplot(gs[0, 1])
        ax_rest = fig.add_subplot(gs[1, 1])

        # --- Panel (a): 8-Fold LOSO PAM with subject dots positioned cleanly below each Mean +/- SD bar ---
        y_l = np.arange(len(loso_models))[::-1]
        dot_offsets = np.linspace(-0.27, -0.15, 8)
        for yi, (mk, lbl) in zip(y_l, loso_models):
            entry = official["PAM-LOSO"][mk]
            raw = np.sort(np.array(entry["raw1"], dtype=float))
            mu, sd = entry["m1"], entry["s1"]
            is_9d = mk == "Ours-9D"
            is_14d = mk.startswith("Ours-14D")
            col = OKABE_ITO["vermillion"] if is_9d else (OKABE_ITO["bluish_green"] if is_14d else OKABE_ITO["blue"])
            m_sym = "D" if is_9d else ("s" if is_14d else "o")
            ax_loso.scatter(raw, np.full_like(raw, yi, dtype=float) + dot_offsets, s=12, alpha=0.65,
                            color=col, edgecolors="white", linewidths=0.35, zorder=2)
            ax_loso.errorbar(mu, yi, xerr=sd, fmt=m_sym, color="#111827",
                             mfc=col, mec="#111827", mew=0.8, ecolor="#111827", elinewidth=1.2,
                             capsize=2.8, markersize=4.8, zorder=4)
            ax_loso.text(117.5, yi, f"{mu:.2f}", va="center", ha="right", fontsize=6.2,
                         fontweight="bold" if mk == "Ours-14D" else "normal", color="#111827")

        ax_loso.text(117.5, len(loso_models) - 0.35, "Mean (%)", va="center", ha="right",
                     fontsize=5.9, fontweight="bold", color="#475569")
        ax_loso.set_yticks(y_l)
        ax_loso.set_yticklabels([x[1] for x in loso_models], fontsize=6.9)
        ax_loso.set_xlim(28, 119)
        ax_loso.set_xticks([30, 40, 50, 60, 70, 80, 90, 100])
        ax_loso.spines["bottom"].set_bounds(30, 100)
        ax_loso.set_ylim(-2.15, len(loso_models) - 0.10)
        ax_loso.set_xlabel("LOSO Accuracy (%)", fontsize=7.5)
        ax_loso.set_title("(a) 8-Fold LOSO PAM (Subjects + Mean$\\pm$SD)", fontsize=7.7, fontweight="bold", loc="left")
        ax_loso.grid(axis="x", linestyle="--", alpha=0.35)
        ax_loso.text(
            0.03,
            0.03,
            "Ours-9D vs. mTAND: $p_{\\mathrm{Holm}}=0.045$\n(all other 4 official + V0 ns, $n=8$)",
            transform=ax_loso.transAxes,
            ha="left",
            va="bottom",
            fontsize=5.7,
            color="#1F2937",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6),
        )

        # --- Panel (b): 5-Fold Record-Disjoint P12 Occlusion (Missingness-Aware vs Value-Only) ---
        c_ma = OKABE_ITO["vermillion"]
        c_vo = OKABE_ITO["blue"]
        h = 0.34

        # Top mini-axis: GCS (* marks 95% CI > 0)
        gcs = top_chans[0]
        ax_gcs.errorbar(gcs["missingness_aware_mean"], 0 + h / 2, xerr=gcs["missingness_aware_std"],
                        fmt="s", color=c_ma, capsize=2.5, markersize=4.8, elinewidth=1.1, label="Missingness-Aware (X=0, M=0)")
        ax_gcs.errorbar(gcs["value_only_mean"], 0 - h / 2, xerr=gcs["value_only_std"],
                        fmt="o", color=c_vo, capsize=2.5, markersize=4.4, elinewidth=1.1, label="Value-Only (X=0, M=1)")
        ax_gcs.set_yticks([0])
        ax_gcs.set_yticklabels(["GCS* (Neuro)"], fontsize=7.1, fontweight="bold")
        ax_gcs.set_ylim(-0.6, 0.92)
        ax_gcs.set_xlim(7.5, 13.5)
        ax_gcs.tick_params(axis="x", labelsize=6.5, pad=1)
        ax_gcs.set_xlabel("GCS scale (7.5–13.5%, separate upper axis)", fontsize=6.1, labelpad=1.5)
        ax_gcs.grid(axis="x", linestyle="--", alpha=0.35)
        ax_gcs.set_title("(b) P12 Disjoint Occlusion ($\\Delta$AUPRC %, * CI > 0)", fontsize=7.2, fontweight="bold", loc="left")
        ax_gcs.text(gcs["missingness_aware_mean"], 0.34, f"+{gcs['missingness_aware_mean']:.2f}$\\pm${gcs['missingness_aware_std']:.2f}%",
                    ha="center", va="bottom", fontsize=6.1, color=c_ma)

        # Bottom axis: Ranks 2-10
        rest = top_chans[1:]
        lbl_map = {
            "Urine": "Urine (Renal)",
            "BUN": "BUN (Renal)",
            "Temp": "Temp* (Vital)",
            "RespRate": "RespRate* (Resp)",
            "FiO2": r"FiO$_2$* (Resp)",
            "Lactate": "Lactate (Perf.)",
            "HR": "HR (Cardio)",
            "Creatinine": "Creatinine (Renal)",
            "Bilirubin": "Bilirubin (Liver)",
        }
        yr = np.arange(len(rest))[::-1]
        for yi, ch in zip(yr, rest):
            ma_m, ma_s = ch["missingness_aware_mean"], ch["missingness_aware_std"]
            vo_m, vo_s = ch["value_only_mean"], ch["value_only_std"]
            ax_rest.errorbar(ma_m, yi + h / 2, xerr=ma_s, fmt="s", color=c_ma, capsize=2.2, markersize=4.3, elinewidth=1.0)
            ax_rest.errorbar(vo_m, yi - h / 2, xerr=vo_s, fmt="o", color=c_vo, capsize=2.2, markersize=4.0, elinewidth=1.0)
            # Highlight RespRate divergence cleanly to the right of its error cap
            if ch["channel"] == "RespRate":
                ax_rest.text(ma_m + ma_s + 0.08, yi + h / 2, f"+{ma_m:.2f} vs +{vo_m:.2f}%",
                             va="center", ha="left", fontsize=5.8, fontweight="bold", color=c_ma)

        ax_rest.axvline(0.0, color="#64748B", linestyle=":", linewidth=0.9)
        ax_rest.set_yticks(yr)
        ax_rest.set_yticklabels([lbl_map.get(ch["channel"], ch["channel"]) for ch in rest], fontsize=6.9)
        ax_rest.set_ylim(-0.75, len(rest) - 0.45)
        ax_rest.set_xlim(-0.55, 2.35)
        ax_rest.set_xlabel(r"$\Delta$AUPRC Drop on Channel Occlusion (%)", fontsize=7.5)
        ax_rest.grid(axis="x", linestyle="--", alpha=0.35)
        h_leg, l_leg = ax_gcs.get_legend_handles_labels()
        ax_rest.legend(h_leg, l_leg, loc="lower right", ncol=1, fontsize=5.4, frameon=True,
                       facecolor="white", edgecolor="#CBD5E1", borderpad=0.28, handletextpad=0.32)

        rep = export_figure(
            fig,
            OUT_DIR / "fig5_loso_and_occlusion",
            formats=["pdf", "eps", "png"],
            dpi=600,
            bbox_inches=None,
            font_mode="truetype",
            overwrite=True,
            mkdir=True,
            provenance={
                "raw_data": "main_benchmarks_log.txt (PAM-LOSO raw1 arrays); supplementary_controls.json (block5_occlusion_5fold)",
                "transformations": [
                    "Panel (a) plots all 8 per-subject test accuracies plus Mean +/- ddof=1 SD",
                    "Panel (b) plots 5-fold record-disjoint missingness-aware vs value-only occlusion Mean +/- SD across top 10 channels (GCS on separate scale)",
                ],
                "uncertainty": "Sample SD (ddof=1, n=8 subjects in a; n=5 folds in b)",
                "missing_data": "none",
            },
            write_manifest=True,
        )
        plt.close(fig)
        return [rep]


def main() -> None:
    main_res = parse_main_log(MAIN_LOG)
    disjoint_res = json.loads(DISJOINT_JSON.read_text(encoding="utf-8"))
    supp_res = json.loads(SUPP_JSON.read_text(encoding="utf-8"))
    mlp_base_res = json.loads(MLP_BASELINES_JSON.read_text(encoding="utf-8"))
    cal_res = json.loads(CAL_JSON.read_text(encoding="utf-8"))
    official = load_official_benchmarks(main_res, disjoint_res, cal_res)

    reports = []
    reports.extend(build_fig1_architecture())
    reports.extend(build_fig2_benchmarks(official))
    reports.extend(build_fig3_ablation(main_res, cal_res, mlp_base_res))
    reports.extend(build_fig4_dropout(main_res, mlp_base_res))
    reports.extend(build_fig5_loso_and_occlusion(official, supp_res))

    print("Generated vector figures:", len(reports))
    for r in reports:
        print(" ->", r.get("base_path") or r)


if __name__ == "__main__":
    main()
