"""Recompute all exploratory Nadeau-Bengio (2003) statistics from archived ./results/ logs.

Lightweight CPU-only script (NumPy + SciPy only; no PyTorch or Matplotlib required)
reproducing every p_NB, within-benchmark Holm-adjusted p_NB,H, paired Cohen's d,
and fold win count (W/K) across Tables 1, 4, A2, and B1--B4.
"""

from __future__ import annotations

import argparse
import math
import json
import pathlib
import re
import sys

import numpy as np
from scipy.stats import t as t_dist

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moment_interval_former.stats import holm_bonferroni, nadeau_bengio_corrected_t, summarize_folds


def _load_json(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_official_p12_ours9d_auprc(main_log_path: pathlib.Path) -> list[float]:
    txt = main_log_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"--> \[Ours-9D \| P12\].*?raw2=\[([^\]]+)\]", txt)
    if not m:
        raise RuntimeError(f"Could not locate raw2 for [Ours-9D | P12] in {main_log_path}")
    return [float(x.strip()) for x in m.group(1).split(",")]


def _load_official_benchmarks(results_dir: pathlib.Path) -> dict[str, dict[str, dict]]:
    """Assemble the 4-dataset x 6-comparator dictionary strictly relative to results_dir."""
    off_dir = results_dir / "official_baselines"
    disjoint_res = _load_json(results_dir / "p12_disjoint_and_pam_checks.json")
    cal_res = _load_json(results_dir / "calibration_and_unified_controls.json")

    p12_c = _load_json(off_dir / "official_p12_baselines_results.json")
    p12_s = _load_json(off_dir / "official_seft_results.json")
    p12_h = _load_json(off_dir / "official_p12_hipatch_results.json")
    p19_1 = _load_json(off_dir / "official_p19_baselines_results.json")
    p19_2 = _load_json(off_dir / "official_p19_hipatch_results.json")
    pam_1 = _load_json(off_dir / "official_pam_baselines_results.json")
    pam_2 = _load_json(off_dir / "official_pam_hipatch_results.json")

    def _cal_entry(ds_cal: str, mk: str) -> dict:
        e = cal_res["part_a"][ds_cal][mk]
        return {"raw1": e["raw_m1"], "raw2": e["raw_m2"], "m1": e["m1"], "s1": e["m1_std"], "m2": e["m2"], "s2": e["m2_std"]}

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
            "Ours-14D-NoGate": _cal_entry("P12-Disjoint", "Ours-14D-NoGate"),
        },
        "P19-Disjoint": {
            "V0": _cal_entry("P19-Disjoint", "V0"),
            "SeFT": p19_1["models"]["SeFT-Official"],
            "mTAND": p19_1["models"]["mTAND-Official+Static"],
            "Raindrop_v2": p19_1["models"]["Raindrop_v2-Aligned"],
            "Warpformer": p19_1["models"]["Warpformer-Official+Static"],
            "Hi-Patch": p19_2["models"]["Hi-Patch-Official"],
            "Ours-9D": _cal_entry("P19-Disjoint", "Ours-9D"),
            "Ours-14D": _cal_entry("P19-Disjoint", "Ours-14D"),
            "Ours-14D-NoGate": _cal_entry("P19-Disjoint", "Ours-14D-NoGate"),
        },
        "PAM-NoOverlap": {
            "V0": _cal_entry("PAM-NoOverlap", "V0"),
            "SeFT": pam_1["datasets"]["PAM-NoOverlap"]["SeFT-Official"],
            "mTAND": pam_1["datasets"]["PAM-NoOverlap"]["mTAND-Official"],
            "Raindrop_v2": pam_1["datasets"]["PAM-NoOverlap"]["Raindrop_v2-Aligned"],
            "Warpformer": pam_1["datasets"]["PAM-NoOverlap"]["Warpformer-Official"],
            "Hi-Patch": pam_2["datasets"]["PAM-NoOverlap"]["Hi-Patch-Official"],
            "Ours-9D": _cal_entry("PAM-NoOverlap", "Ours-9D"),
            "Ours-14D": _cal_entry("PAM-NoOverlap", "Ours-14D"),
            "Ours-14D-NoGate": _cal_entry("PAM-NoOverlap", "Ours-14D-NoGate"),
        },
        "PAM-LOSO": {
            "V0": _cal_entry("PAM-LOSO", "V0"),
            "SeFT": pam_1["datasets"]["PAM-LOSO"]["SeFT-Official"],
            "mTAND": pam_1["datasets"]["PAM-LOSO"]["mTAND-Official"],
            "Raindrop_v2": pam_1["datasets"]["PAM-LOSO"]["Raindrop_v2-Aligned"],
            "Warpformer": pam_1["datasets"]["PAM-LOSO"]["Warpformer-Official"],
            "Hi-Patch": pam_2["datasets"]["PAM-LOSO"]["Hi-Patch-Official"],
            "Ours-9D": _cal_entry("PAM-LOSO", "Ours-9D"),
            "Ours-14D": _cal_entry("PAM-LOSO", "Ours-14D"),
            "Ours-14D-NoGate": _cal_entry("PAM-LOSO", "Ours-14D-NoGate"),
        },
    }


def _nb_diff_p(diffs: np.ndarray, ratio: float) -> float:
    k = len(diffs)
    se = math.sqrt((1.0 / k + ratio) * float(diffs.var(ddof=1)))
    if se <= 1e-12:
        return 1.0 if abs(float(diffs.mean())) <= 1e-12 else 0.0
    t_stat = abs(float(diffs.mean()) / se)
    return round(float(2.0 * t_dist.sf(t_stat, df=k - 1)), 6)


def print_main_and_appendix_tables(results_dir: pathlib.Path) -> None:
    """Print Tables B1, B3, and B4 (4 datasets x 6 baselines + internal comparisons)."""
    official = _load_official_benchmarks(results_dir)
    ds_map = {
        "P12-Disjoint": (2.0 / 7.0, "AUROC", "AUPRC"),
        "P19-Disjoint": (2.0 / 7.0, "AUROC", "AUPRC"),
        "PAM-NoOverlap": (2.0 / 7.0, "Acc", "Macro-F1"),
        "PAM-LOSO": (1.0 / 6.0, "Acc", "Macro-F1"),
    }
    baselines = ["V0", "SeFT", "mTAND", "Raindrop_v2", "Warpformer", "Hi-Patch"]

    print("=== Tables B1 / B3 / B4: 4-Dataset Cross-Cohort Benchmarks (Ref: Ours-9D) ===")
    for ds_name, (ratio, m1_name, m2_name) in ds_map.items():
        ref = official[ds_name]["Ours-9D"]
        ref_summ = summarize_folds(ref["raw1"], ref["raw2"], m1_name, m2_name)
        print(
            f"\n[{ds_name} | K={len(ref['raw1'])} | n_test/n_train={ratio:.6f}] "
            f"Ours-9D: {m1_name}={ref_summ['m1']:.2f}+-{ref_summ['s1']:.2f} {ref_summ['ci1']} | "
            f"{m2_name}={ref_summ['m2']:.2f}+-{ref_summ['s2']:.2f} {ref_summ['ci2']}"
        )

        p1_list = [nadeau_bengio_corrected_t(official[ds_name][b]["raw1"], ref["raw1"], ratio) for b in baselines]
        p2_list = [nadeau_bengio_corrected_t(official[ds_name][b]["raw2"], ref["raw2"], ratio) for b in baselines]
        h1 = holm_bonferroni([x["p_nb"] for x in p1_list])
        h2 = holm_bonferroni([x["p_nb"] for x in p2_list])

        for idx, b in enumerate(baselines):
            r1, r2 = p1_list[idx], p2_list[idx]
            print(
                f"  {b:<13} | {m1_name}: p_NB={r1['p_nb']:.4f}, p_NB,H={h1[idx]:.4f}, d={r1['cohen_d']:+.2f}, W/K={r1['wins']}/{r1['k']} "
                f"| {m2_name}: p_NB={r2['p_nb']:.4f}, p_NB,H={h2[idx]:.4f}, d={r2['cohen_d']:+.2f}, W/K={r2['wins']}/{r2['k']}"
            )

        for variant in ["Ours-14D", "Ours-14D-NoGate"]:
            entry = official[ds_name][variant]
            r1 = nadeau_bengio_corrected_t(entry["raw1"], ref["raw1"], ratio)
            r2 = nadeau_bengio_corrected_t(entry["raw2"], ref["raw2"], ratio)
            print(
                f"  {variant:<13} | {m1_name}: p_NB={r1['p_nb']:.4f}, W/K={r1['wins']}/{r1['k']} "
                f"| {m2_name}: p_NB={r2['p_nb']:.4f}, W/K={r2['wins']}/{r2['k']}"
            )

    ref_p12 = official["P12-Disjoint"]["Ours-9D"]
    tp = _load_json(results_dir / "official_baselines" / "official_tpatchgnn_results.json")["models"]["t-PatchGNN-Official"]
    tc = _load_json(results_dir / "official_baselines" / "official_p12_timecheat_results.json")["models"]["TimeCHEAT-Official"]
    print("\n=== Table B3 Add-on: Additional P12 Graph-Repository Benchmarks ===")
    for name, mod in [("t-PatchGNN", tp), ("TimeCHEAT", tc)]:
        r1 = nadeau_bengio_corrected_t(mod["raw1"], ref_p12["raw1"], 2.0 / 7.0)
        r2 = nadeau_bengio_corrected_t(mod["raw2"], ref_p12["raw2"], 2.0 / 7.0)
        print(
            f"  {name:<13} | AUROC: p_NB={r1['p_nb']:.4f}, W/K={r1['wins']}/{r1['k']} "
            f"| AUPRC: p_NB={r2['p_nb']:.4f}, W/K={r2['wins']}/{r2['k']}"
        )


def print_table_a2_and_b2(results_dir: pathlib.Path) -> None:
    """Print Table A2 (A--B) and Table B2 (A--B) exploratory controls."""
    disjoint_res = _load_json(results_dir / "p12_disjoint_and_pam_checks.json")
    mlp_res = _load_json(results_dir / "p12_disjoint_baselines_and_mlp.json")
    cal_res = _load_json(results_dir / "calibration_and_unified_controls.json")

    ref_9d = disjoint_res["p12_disjoint"]["Ours-9D"]
    print("\n=== Table A2(A): P12-Disjoint Matched 9-D Moment-MLP Controls (n_test/n_train=2/7) ===")
    for name, entry in [
        ("V0", disjoint_res["p12_disjoint"]["V0"]),
        ("Moment-MLP-9D-NoGate", mlp_res["disjoint_p12_mlp_9d"]["Moment-MLP-9D-NoGate"]),
        ("Moment-MLP-9D-Gated", mlp_res["disjoint_p12_mlp_9d"]["Moment-MLP-9D-Gated"]),
        ("Ours-14D", disjoint_res["p12_disjoint"]["Ours-14D"]),
    ]:
        r1 = nadeau_bengio_corrected_t(entry["raw1"], ref_9d["raw1"], 2.0 / 7.0)
        r2 = nadeau_bengio_corrected_t(entry["raw2"], ref_9d["raw2"], 2.0 / 7.0)
        print(f"  {name:<22} | AUROC p_NB={r1['p_nb']:.4f} | AUPRC p_NB={r2['p_nb']:.4f} ({r2['wins']}/{r2['k']} folds)")

    off_ref_auprc = _parse_official_p12_ours9d_auprc(results_dir / "main_benchmarks_log.txt")
    print("\n=== Sect. 3.2: P12 Official 5-Split 80/10/10 Matched 9-D MLP Controls (n_test/n_train=1/8) ===")
    for name in ["Moment-MLP-9D-NoGate", "Moment-MLP-9D-Gated"]:
        r2 = nadeau_bengio_corrected_t(mlp_res["official_p12_mlp_9d"][name]["raw2"], off_ref_auprc, 1.0 / 8.0)
        print(f"  {name:<22} | AUPRC p_NB={r2['p_nb']:.4f}, d={r2['cohen_d']:+.2f}, W/K={r2['wins']}/{r2['k']}")

    print("\n=== Table A2(B): Two-Seed PAM 60% Masking (n_test/n_train=2/7) ===")
    pam_cal = cal_res["part_a"]["PAM-NoOverlap"]
    r_s42 = nadeau_bengio_corrected_t(pam_cal["V0"]["raw_m1"], pam_cal["Ours-9D"]["raw_m1"], 2.0 / 7.0)
    s43 = disjoint_res["pam_mask_seeds"]["43"]
    r_s43 = nadeau_bengio_corrected_t(s43["V0"]["raw1"], s43["Ours-9D"]["raw1"], 2.0 / 7.0)
    print(f"  mask_seed=42 | Acc p_NB={r_s42['p_nb']:.4f}, W/K={r_s42['wins']}/{r_s42['k']}")
    print(f"  mask_seed=43 | Acc p_NB={r_s43['p_nb']:.4f}, W/K={r_s43['wins']}/{r_s43['k']}")

    print("\n=== Table B2(A--B): Unified Tesla T4 Sensitivity Controls (n_test/n_train=2/7) ===")
    p12_b = cal_res["part_b"]["P12-Disjoint"]
    pam_b = cal_res["part_b"]["PAM-NoOverlap"]
    r_norm_p12_1 = nadeau_bengio_corrected_t(p12_b["Ours-9D-NormTE"]["raw_m1"], p12_b["PreNorm-NoInputLN"]["raw_m1"], 2.0 / 7.0)
    r_norm_p12_2 = nadeau_bengio_corrected_t(p12_b["Ours-9D-NormTE"]["raw_m2"], p12_b["PreNorm-NoInputLN"]["raw_m2"], 2.0 / 7.0)
    r_norm_pam_1 = nadeau_bengio_corrected_t(pam_b["Ours-9D-NormTE"]["raw_m1"], pam_b["Ours-9D-RawTE"]["raw_m1"], 2.0 / 7.0)
    r_norm_pam_2 = nadeau_bengio_corrected_t(pam_b["Ours-9D-NormTE"]["raw_m2"], pam_b["Ours-9D-RawTE"]["raw_m2"], 2.0 / 7.0)
    print(f"  P12 NormTE  | AUROC/AUPRC p_NB={r_norm_p12_1['p_nb']:.4f} / {r_norm_p12_2['p_nb']:.4f}")
    print(f"  PAM NormTE  | Acc/F1 p_NB={r_norm_pam_1['p_nb']:.4f} / {r_norm_pam_2['p_nb']:.4f}")

    b_ref9 = p12_b["PreNorm-NoInputLN"]
    b_ref14 = p12_b["Ours-14D-Base"]
    for label, cand, ref in [
        ("PreNorm-InputLN", p12_b["PreNorm-InputLN"], b_ref9),
        ("PostNorm-NoInputLN", p12_b["PostNorm-NoInputLN"], b_ref9),
        ("PostNorm-InputLN", p12_b["PostNorm-InputLN"], b_ref9),
        ("Ours-9D-MaskAttn", p12_b["Ours-9D-MaskAttn"], b_ref9),
        ("Ours-9D-dtShuf", p12_b["Ours-9D-dtShuf"], b_ref9),
        ("Ours-9D-BranchBShuf", p12_b["Ours-9D-BranchBShuf"], b_ref9),
        ("Ours-14D-MaskAttn", p12_b["Ours-14D-MaskAttn"], b_ref14),
        ("Ours-14D-MaskShrink", p12_b["Ours-14D-MaskShrink"], b_ref14),
        ("Ours-14D-dtShuf", p12_b["Ours-14D-dtShuf"], b_ref14),
        ("Ours-14D-BranchBShuf", p12_b["Ours-14D-BranchBShuf"], b_ref14),
    ]:
        r1 = nadeau_bengio_corrected_t(cand["raw_m1"], ref["raw_m1"], 2.0 / 7.0)
        r2 = nadeau_bengio_corrected_t(cand["raw_m2"], ref["raw_m2"], 2.0 / 7.0)
        print(f"  {label:<22} | AUROC/AUPRC p_NB={r1['p_nb']:.4f} / {r2['p_nb']:.4f}")

    drop_9_joint = np.asarray(b_ref9["raw_m2"]) - np.asarray(p12_b["Ours-9D-dtShuf"]["raw_m2"])
    drop_14_joint = np.asarray(b_ref14["raw_m2"]) - np.asarray(p12_b["Ours-14D-dtShuf"]["raw_m2"])
    drop_9_iso = np.asarray(b_ref9["raw_m2"]) - np.asarray(p12_b["Ours-9D-BranchBShuf"]["raw_m2"])
    drop_14_iso = np.asarray(b_ref14["raw_m2"]) - np.asarray(p12_b["Ours-14D-BranchBShuf"]["raw_m2"])
    print(f"  DiD AUPRC Drop Joint    | 14D vs 9D p_NB={_nb_diff_p(drop_14_joint - drop_9_joint, 2.0 / 7.0):.4f}")
    print(f"  DiD AUPRC Drop BranchB  | 14D vs 9D p_NB={_nb_diff_p(drop_14_iso - drop_9_iso, 2.0 / 7.0):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute all manuscript Nadeau-Bengio statistics from archived JSON/TXT logs.")
    parser.add_argument("--results_dir", type=pathlib.Path, default=ROOT / "results", help="Directory containing archived benchmark result logs.")
    args = parser.parse_args()
    print_main_and_appendix_tables(args.results_dir)
    print_table_a2_and_b2(args.results_dir)


if __name__ == "__main__":
    main()
