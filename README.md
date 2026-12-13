# MomentIntervalFormer

PyTorch implementation, internal ablation runners, official external repository benchmarks, figure-generation code, and result logs for:

> **MomentIntervalFormer: observed-moment and continuous-time learning for irregular ICU and wearable time-series classification**

## Repository Layout

```text
MomentIntervalFormer/
├── LICENSE
├── README.md
├── requirements.txt
├── moment_interval_former/
│   ├── __init__.py                             # Core MomentIntervalFormer exports & statistical helpers
│   ├── model.py                                # ContinuousTimeEncoding and MomentIntervalFormer
│   ├── data.py                                 # P12, P19, PAMAP2 loaders, train-only standardization, and corruption transforms
│   ├── stats.py                                # Pure NumPy/SciPy exploratory fold-interval & Nadeau-Bengio statistical helpers (no PyTorch dependency)
│   └── training.py                             # Training loops, evaluation metrics, and bootstrap utilities
├── scripts/
│   ├── run_main_benchmarks.py                  # Main MomentIntervalFormer variants (V0, Ours-9D/14D), P12 semantic subsets & dropout
│   ├── eval_disjoint_and_pam_sensitivity.py    # Record-disjoint P12 (V0, Ours-9D/14D), PAM LR probe, and two-seed PAM masking
│   ├── eval_moment_mlp_ablations.py            # Record-disjoint & official P12 matched 9-D Moment-MLP ablations
│   ├── eval_occlusion_and_controls.py          # Record-disjoint 5-fold P12 channel occlusion attribution (Fig. 5b)
│   ├── eval_calibration_and_ablations.py       # Unified calibration (Brier/ECE via Platt/Temp scaling) & Table B2(A--B) controls
│   ├── eval_fp32_runtime.py                    # Isolated pure-FP32 (use_amp=False) default & matched-small-batch timing benchmark
│   ├── eval_convergence_probes.py              # P19 mTAND diagnostic probes & 50-epoch P12 convergence checks
│   ├── recompute_paper_stats.py                # Recomputes all exploratory Nadeau-Bengio p_NB / p_NB,H tables from ./results/
│   ├── plot_paper_figures.py                   # Regenerates Figs. 1--5 (PDF, 600-DPI PNG; optional EPS) from ./results/
│   ├── fig1_architecture.tex                   # Standalone TikZ architecture diagram for Fig. 1
│   └── official_baselines/                     # 4-dataset x 5-official-repository benchmark + P12 diagnostics
│       ├── run_official_p12_baselines.py       # P12-Disjoint: mTAND+Static, Warpformer+Static, Raindrop_v2
│       ├── run_official_seft.py                # P12-Disjoint: SeFT (TensorFlow)
│       ├── run_official_hipatch.py             # P12-Disjoint: Hi-Patch
│       ├── run_official_p19_baselines.py       # P19-Disjoint: SeFT, mTAND+Static, Warpformer+Static, Raindrop_v2
│       ├── run_official_p19_hipatch.py         # P19-Disjoint: Hi-Patch
│       ├── run_official_pam_baselines.py       # PAM-NoOverlap & PAM-LOSO: SeFT, mTAND, Warpformer, Raindrop_v2
│       ├── run_official_pam_hipatch.py         # PAM-NoOverlap & PAM-LOSO: Hi-Patch
│       ├── run_official_tpatchgnn.py           # P12 diagnostic exclusion: forecasting-native t-PatchGNN
│       └── run_official_timecheat.py           # P12 diagnostic exclusion: multi-task TimeCHEAT (native classification interface)
└── results/
    ├── main_benchmarks_log.txt                 # MomentIntervalFormer benchmarks (V0, Ours-9D/14D), P12 semantic subsets & sensor dropout
    ├── p12_disjoint_and_pam_checks.json        # Record-disjoint P12 (V0, Ours-9D, Ours-14D), PAM LR & two-seed mask checks
    ├── p12_disjoint_baselines_and_mlp.json     # Matched 9-D Moment-MLP controls & parity check
    ├── supplementary_controls.json             # Record-disjoint 5-fold P12 occlusion attribution & attention weights (Fig. 5b)
    ├── supplementary_convergence_probes.json   # P19 mTAND diagnostic probes & 50-epoch P12 convergence checks
    ├── calibration_and_unified_controls.json   # Unified per-epoch clipped Part A (Brier/ECE + Ours-14D-NoGate) & Table B2(A--B) controls
    ├── fp32_runtime_benchmark.json             # Pure-FP32 accuracy & single-T4 timing (default BS & Fold-1 matched small BS)
    └── official_baselines/                     # Verbatim JSON logs for all 4-dataset official runs & P12 diagnostics
        ├── official_p12_baselines_results.json # P12-Disjoint: mTAND+Static, Warpformer+Static, Raindrop_v2
        ├── official_seft_results.json          # P12-Disjoint: SeFT
        ├── official_p12_hipatch_results.json   # P12-Disjoint: Hi-Patch
        ├── official_p19_baselines_results.json # P19-Disjoint: SeFT, mTAND+Static, Warpformer+Static, Raindrop_v2
        ├── official_p19_hipatch_results.json   # P19-Disjoint: Hi-Patch
        ├── official_pam_baselines_results.json # PAM-NoOverlap & PAM-LOSO: SeFT, mTAND, Warpformer, Raindrop_v2
        ├── official_pam_hipatch_results.json   # PAM-NoOverlap & PAM-LOSO: Hi-Patch
        ├── official_tpatchgnn_results.json     # P12 diagnostic exclusion: t-PatchGNN
        └── official_p12_timecheat_results.json # P12 diagnostic exclusion: TimeCHEAT
```

## 4-Dataset x 5-Official-Repository Benchmark Summary

All external baseline runs execute the unmodified core architectures from five classification-capable upstream repositories under the identical zero-leakage protocol (shared fold partitions, integer seeds `{43..47}` for 5-fold CV and `{43..50}` for 8-fold LOSO, fold-internal train-only standardization, inverse-prevalence BCE weighting on P12/P19, and validation-AUROC/Accuracy selection), with **`Ours-9D`** serving as the single primary reference across all four datasets.

| Model (Official Repo @ SHA) | P12-Disjoint (AUROC / AUPRC, Time) | P19-Disjoint (AUROC / AUPRC, Time) | PAM-5F (Acc / F1, Time) | PAM-LOSO (Acc / F1, Time) |
| :--- | :---: | :---: | :---: | :---: |
| `V0` (Branch A Backbone) | 84.33 / 48.92 (31.4 s) | 92.65 / 57.72 (34.4 s) | 91.22 / 91.13 (28.8 s) | 81.57 / 78.69 (30.9 s) |
| `SeFT` (`BorgwardtLab/Set_Functions_for_Time_Series` @ `6abd69c`) | 84.44 / 48.39 (100.4 s) | 92.03 / 56.12 (183.1 s) | 92.98 / 92.98 (238.6 s) | 83.15 / 78.90 (255.3 s) |
| `mTAND` (`reml-lab/mTAN` @ `7a3d536`; `+Static` on P12/P19) | **86.15** / 53.69 (205.1 s) | 83.68 / 27.37 (201.2 s) | 90.53 / 90.65 (72.8 s) | 69.84 / 65.43 (78.3 s) |
| `Raindrop_v2` (`mims-harvard/Raindrop` @ `892eb57`) | 82.07 / 44.68 (893.4 s) | 88.21 / 45.63 (1,405.4 s) | 90.53 / 90.59 (426.7 s) | 84.09 / 82.24 (445.8 s) |
| `Warpformer` (`imJiawen/Warpformer` @ `377d64d`; `+Static` on P12/P19) | 86.02 / 53.24 (1,536.9 s) | 92.65 / 57.37 (2,490.9 s) | 93.70 / 93.70 (2,491.5 s) | 83.25 / 79.86 (2,726.6 s) |
| `Hi-Patch` (`qianlima-lab/Hi-Patch` @ `ae3cb7c`) | 85.15 / 50.64 (1,841.6 s) | 91.12 / 51.53 (2,731.8 s) | **93.85 / 93.86** (4,223.8 s) | 79.97 / 76.16 (4,753.6 s) |
| **`Ours-9D` (Primary Ref., 106K)** | 85.79 / 54.07 (39.3 s) | 93.07 / 59.58 (52.2 s) | 92.71 / 92.64 (31.1 s) | 84.13 / 81.19 (33.3 s) |
| **`Ours-14D` (+PP & Dir, 107K)** | 85.77 / **54.17** (39.1 s) | **93.42 / 60.83** (51.3 s) | 92.67 / 92.59 (31.1 s) | **85.79** / 83.23 (33.5 s) |
| **`Ours-14D-NoGate` (106K)** | 85.98 / 53.82 (41.6 s*) | **93.42** / 59.92 (51.4 s*) | 92.37 / 92.25 (32.5 s*) | 85.09 / **83.97** (34.0 s*) |

*\*For `Ours-14D-NoGate`, wall-clock times reflect unified calibration runs including post-training scoring hooks (Tables B3--B4).*

**Post-Hoc Probability Calibration (`results/calibration_and_unified_controls.json`):** Validation-fitted Platt scaling reduces weighted-BCE raw Brier scores (and ECE) for `Ours-9D` from `0.1579 -> 0.0896` (ECE `0.1882 -> 0.0208`) on P12-Disjoint and `0.1081 -> 0.0288` (ECE `0.1605 -> 0.0064`) on P19-Disjoint; validation-fitted temperature scaling reduces raw Brier on unweighted PAM from `0.1184 -> 0.1163` (ECE `0.0363 -> 0.0309`) on PAM-5F and `0.2579 -> 0.2487` (ECE `0.0935 -> 0.0743`) on PAM-LOSO.

*P12 diagnostic exclusions (additional graph repositories under-converging within the 20-epoch classification budget)*:
- `t-PatchGNN` (`usail-hkust/t-PatchGNN` @ `939e0f5`, forecasting-native with static-aware classification head): 77.92 +/- 8.98 AUROC / 40.36 +/- 13.43 AUPRC (757.2 s/fold; stalled near 68--69% val AUROC on 2/5 folds).
- `TimeCHEAT` (`Alrash/TimeCHEAT` @ `2070bfc`, multi-task model via native `downstream="classification"` interface without static covariates): 70.30 +/- 10.59 AUROC / 30.68 +/- 9.43 AUPRC (3,252.9 s/fold; under-converged under `ReduceLROnPlateau(patience=10)`).

## File Mapping

| Script | Result Log | Manuscript Sections & Figures |
| :--- | :--- | :--- |
| `scripts/official_baselines/*.py` | `results/official_baselines/*.json` | Tables 1, 2, 4, A1, B1, B3--B4; Figs. 2, 5(a) |
| `scripts/run_main_benchmarks.py` | `results/main_benchmarks_log.txt` | Tables 1--4; Figs. 2--5; P12 semantic subsets & sensor dropout |
| `scripts/eval_disjoint_and_pam_sensitivity.py` | `results/p12_disjoint_and_pam_checks.json` | Tables 1, A2(A--B), B1; Fig. 2(a) |
| `scripts/eval_moment_mlp_ablations.py` | `results/p12_disjoint_baselines_and_mlp.json` | Table 3, Table A2(A); Figs. 3(b), 4 |
| `scripts/eval_occlusion_and_controls.py` | `results/supplementary_controls.json` | Sole occlusion attribution log for 5-fold P12-Disjoint (Fig. 5b) |
| `scripts/eval_calibration_and_ablations.py` | `results/calibration_and_unified_controls.json` | Tables 1, 4, B2(A--B), B3--B4; Figs. 2, 5(a) |
| `scripts/eval_fp32_runtime.py` | `results/fp32_runtime_benchmark.json` | Table 2, Abstract, Sect. 2.2, 4.3, Conclusion |
| `scripts/eval_convergence_probes.py` | `results/supplementary_convergence_probes.json` | Sect. 3.1 (mTAND P19 diagnostics) & Sect. 4.3 (50-epoch convergence) |
| `scripts/recompute_paper_stats.py` | Reads `./results/*` | Reproduces exploratory $p_{\text{NB}}$, $p_{\text{NB,H}}$, Cohen's $d$, and $W/K$ for Tables A2, B1--B4 |
| `scripts/plot_paper_figures.py` | Reads `./results/*` | Writes Figs. 1--5 to `./figures_reproduced/` |

## Public Datasets

To comply with dataset redistribution terms, raw data files are not included. Download the original public benchmarks from their official sources:

1. **PhysioNet Challenge 2012 (P12)**: <https://physionet.org/content/challenge-2012/> (preprocessed via the standard `mims-harvard/Raindrop` `P12data` scripts: `ParseData.py`, `IrregularSampling.py`, `remove_outliers.py`; consistent with those zero-filled tensors, observation masks are reconstructed in `moment_interval_former/data.py` as `M = (X != 0)`, treating any exact-zero clinical entry as unobserved).
2. **PhysioNet Challenge 2019 (P19)**: <https://physionet.org/content/challenge-2019/> (whole-stay filtering $2 \le L \le 59$ h as specified in Appendix A).
3. **PAMAP2**: <https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring> (subjects 101--108, non-overlapping 6 s windows $T=600$, 60% uniform observation mask).

## CPU Verification

Run the built-in synthetic-data smoke checks and regenerate all five figures from `./results/` without downloading datasets:

```bash
pip install -r requirements.txt
python scripts/eval_occlusion_and_controls.py --smoke_test
python scripts/eval_calibration_and_ablations.py --smoke_test
python scripts/eval_fp32_runtime.py --smoke_test
python scripts/eval_convergence_probes.py --smoke_test
python scripts/recompute_paper_stats.py
python scripts/plot_paper_figures.py
```

Figures (`fig1`--`fig5` in `.pdf` vector and `600`-DPI `.png` formats) are written to `./figures_reproduced/` (compiling `scripts/fig1_architecture.tex`—which requires LaTeX packages `standalone`, `tikz`, `amsmath`, and `amssymb`—when `pdflatex` is available, with automatic Matplotlib fallback if `pdflatex` or `standalone.cls` is missing). Pass `--eps` to also emit `.eps` exports; prefer `.pdf` vector outputs for submission so translucent uncertainty bands in Figs. 4 and 5(a) render cleanly.

## Full GPU Reproduction

Each model run executed on a single NVIDIA Tesla T4 GPU (16 GB VRAM) using FP16 mixed precision for MomentIntervalFormer backbones, FP32 accumulation for Branch B moment descriptors, epoch-level `CosineAnnealingLR` + gradient-norm clipping at `1.0`, and fold seeds `{43..47}` (5-fold CV) / `{43..50}` (8-fold LOSO):

```bash
# MomentIntervalFormer benchmarks & internal ablations (V0, Ours-9D, Ours-14D, SemGroup, dropout)
python scripts/run_main_benchmarks.py --data_root ./data > results/main_benchmarks_log.txt

# Record-disjoint P12 (V0, Ours-9D/14D), PAM LR probe, and two-seed PAM masking
python scripts/eval_disjoint_and_pam_sensitivity.py --data_root ./data --out_dir ./results

# Matched 9-D Moment-MLP ablations
python scripts/eval_moment_mlp_ablations.py --data_root ./data --out_dir ./results

# Unified calibration (Platt / Temperature Brier & ECE), P12 Ours-14D-NoGate, & Table B2 controls
python scripts/eval_calibration_and_ablations.py --data_root ./data --out_dir ./results

# Isolated pure-FP32 (use_amp=False) default & matched-small-batch timing benchmark
python scripts/eval_fp32_runtime.py --data_root ./data --out_dir ./results

# P19 mTAND diagnostic probes & 50-epoch P12 convergence checks
python scripts/eval_convergence_probes.py --data_root ./data --out_dir ./results --repo_root ./external_repos

# 5-fold P12-Disjoint occlusion attribution (Fig. 5b)
python scripts/eval_occlusion_and_controls.py --data_root ./data --out_dir ./results

# Official external baseline runners accept --data_root, --out_dir, and --repo_root (or env vars IMTS_DATA_ROOT / IMTS_OUT_DIR / IMTS_REPO_ROOT)
python scripts/official_baselines/run_official_p12_baselines.py --data_root ./data --out_dir ./results --repo_root ./external_repos
```

For official external repository compatibility, `Raindrop_v2` and `Hi-Patch` use `torch_geometric.utils.scatter` in place of compiled `torch_scatter`, and `SeFT` runs under TensorFlow 2.21 + `tf-keras` with `seft/models/__init__.py` skipping legacy TF1 `phased_lstm.py`.

## Experimental Protocol & Reproducibility Notes

- **Precision, batch sizes, and wall-clock timing**: `MomentIntervalFormer` defaults to 9-D moments (`mom_dim=9`, matching `Ours-9D`), using FP16 AMP (with FP32 Branch B moments) at batch sizes `128 / 256 / 64` (P12 / P19 / PAM), while upstream baselines run in native FP32 at maximum memory-feasible T4 batch sizes (`P12/P19/PAM`: `SeFT 128/256/16`, `mTAND 64/128/64`, `Raindrop_v2 128/256/32`, `Warpformer 32/64/16`, `Hi-Patch 16/32/8`; `Raindrop_v2` reaches 150.0M PAM parameters due to sequence flattening across $T=600$). `results/fp32_runtime_benchmark.json` records pure-FP32 (`use_amp=False`) `Ours-9D` runs under the identical fold-loop timer (`54.4 s` P12, `42.5 s` P19, `64.9 s` PAM-5F, `69.8 s` LOSO; `1.1x--68.1x` speedups) alongside Fold-1 pure-FP32 benchmarks matched to each baseline batch size (`1.1x--50.6x`; `2.8x--50.6x` on smaller-batch baselines). Table B3 reports unified calibration-run wall-clock times including scoring hooks for internal models.
- **Single-GPU execution on multi-GPU nodes**: Some JSON metadata record `gpu_count: 2` / `ngpus: 2` from dual-T4 environments used to run independent models or folds concurrently; every single model and fold executes strictly on one Tesla T4 GPU without data parallelism.
- **Internal probability calibration**: External baseline scripts save test-fold predictions (`*.npz`) without validation-split logits (`Cal. = --` in Tables B3--B4), so validation-fitted Platt and temperature calibration are evaluated strictly across internal models.
- **PAM-LOSO FP16 variance**: Across repeated FP16 runs of `Ours-14D-NoGate` (`results/main_benchmarks_log.txt` vs. `results/calibration_and_unified_controls.json`), 7 of 8 folds agree to four decimals (`Ours-14D` differs by `<=0.04%`), while Fold 4 (0-based index 3, `seed=46`) shifts early-stopping epoch on its single-subject validation fold (`85.29%/83.58%` vs. `91.89%/91.64%`).
- **Occlusion and convergence controls**: `results/supplementary_controls.json` is the sole occlusion source reported in Sect. 3.5 and Fig. 5(b), recording 5-fold P12-Disjoint occlusion attribution (`block5_occlusion_5fold`, unified epoch-level schedule, `base_auroc=85.90±0.37%`, `base_auprc=54.58±2.78%`) and channel-pooling attention weights. `results/supplementary_convergence_probes.json` records P19 Fold-1 `mTAND (+Static)` sensitivity probes (`20` vs. `50` epochs, `n_query=60`, unweighted CE: `27.46%--30.19%` AUPRC) and 50-epoch P12-Disjoint convergence checks (`Ours-9D` 5/5 folds `85.93/54.37%`, `mTAND (+Static)` F1 `85.16/52.01%`, `Warpformer (+Static)` F1 `86.33/52.09%`, all peaking by epochs 10--20).
- **Exploratory dependence-aware statistics**: Fold-level comparisons use `nadeau_bengio_corrected_t` (Nadeau & Bengio, 2003) in `moment_interval_former/stats.py` with training-overlap factor `test_train_ratio = 2/7` on 5-fold CV (70/10/20), `1/6` on 8-fold LOSO (6/1/1, subject-count approximation), and `1/8` on official 80/10/10 internal P12 splits, alongside within-benchmark `m = 6` Holm-Bonferroni adjustment (`p_NB,H`) and fold win counts (`W/K`). Consistent with Bengio & Grandvalet (2004), all fold intervals and `p_NB` values are treated as exploratory and descriptive summaries rather than confirmatory hypothesis tests. Historical GPU runner logs retain their legacy uncorrected `pt_*` JSON fields; all manuscript exploratory statistics (`p_NB`, `p_NB,H`, Cohen's `d`, `W/K`) are canonically reproduced from `./results/` via `python scripts/recompute_paper_stats.py` (NumPy/SciPy only, no PyTorch required).

## License

Released under the [MIT License](LICENSE).
