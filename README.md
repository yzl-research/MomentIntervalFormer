# MomentIntervalFormer

PyTorch implementation, benchmark runners, plotting code, and result logs for:

> **MomentIntervalFormer: observed-moment and continuous-time learning for irregular ICU and wearable time-series classification**

## Repository Layout

```text
MomentIntervalFormer/
├── LICENSE
├── README.md
├── requirements.txt
├── moment_interval_former/
│   ├── __init__.py                             # Package exports
│   ├── model.py                                # ContinuousTimeEncoding and MomentIntervalFormer
│   ├── baselines.py                            # Capacity-matched baseline re-implementations (SeFT, Raindrop, Warpformer, t-PatchGNN, TimeCHEATLite, HiPatchLite)
│   ├── data.py                                 # P12, P19, PAMAP2 loaders, train-only standardization, and corruption transforms
│   └── training.py                             # Training loops, evaluation metrics, and paired statistical tests
├── scripts/
│   ├── run_main_benchmarks.py                  # Main benchmark & ablation runner
│   ├── run_p12_disjoint_and_pam_checks.py      # Record-disjoint P12, PAM LR probe, and second mask seed runner
│   ├── run_p12_disjoint_baselines_and_mlp.py   # Five-baseline record-disjoint P12 & matched 9-D MLP dropout runner
│   ├── run_p12_disjoint_raindrop.py            # Record-disjoint P12 Raindrop runner
│   ├── run_supplementary_controls.py           # Supplementary controls (2025 baselines, 2x2 Norm grid, occlusion)
│   ├── run_branchb_shuffle_and_normte.py       # Branch-B step permutation & horizon-normalized TE runner
│   ├── plot_paper_figures.py                   # Regenerates Figs. 1--5 from ./results/
│   └── official_baselines/                     # Direct verification against 6 official external repositories (Table B3)
│       ├── run_official_warpformer_raindrop.py # Warpformer & Raindrop_v2 official runners
│       ├── run_official_tpatchgnn.py           # t-PatchGNN official runner
│       ├── run_official_timecheat.py           # TimeCHEAT official runner
│       ├── run_official_hipatch.py             # Hi-Patch official runner
│       └── run_official_seft.py                # SeFT (TensorFlow) official runner
└── results/
    ├── main_benchmarks_log.txt                 # Main benchmark suite (P12 official, P19, PAM-5F, LOSO, ablations, dropout)
    ├── p12_disjoint_and_pam_checks.json        # Record-disjoint P12 (V0, SeFT, Ours-9D/14D), PAM LR & seed checks
    ├── p12_disjoint_baselines_and_mlp.json     # Record-disjoint P12 (Warpformer, t-PatchGNN, 9-D MLPs) & 9-D MLP dropout
    ├── p12_disjoint_raindrop.json              # Record-disjoint P12 (Raindrop)
    ├── supplementary_controls.json             # Appendix B controls (2025 adaptations, 2x2 Norm, equal-step, 5-fold occlusion)
    ├── branchb_shuffle_and_normte.json         # Appendix B controls (Branch-B step shuffle, NormTE)
    └── official_baselines/                     # Verbatim JSON logs for 6/6 official repository runs (Table B3)
        ├── official_baselines_results.json     # Warpformer & Raindrop_v2 (plus Fold-1 Ours-9D parity check)
        ├── official_tpatchgnn_results.json     # t-PatchGNN
        ├── official_remaining_results.json     # TimeCHEAT
        ├── official_hipatch_seft_results.json  # Hi-Patch
        └── official_seft_results.json          # SeFT
```

## File Mapping

| Script | Result Log | Manuscript Sections & Figures |
| :--- | :--- | :--- |
| `scripts/run_main_benchmarks.py` | `results/main_benchmarks_log.txt` | Tables 1--4, Figs. 2(b--d), 3(a), 4, 5(a) |
| `scripts/run_p12_disjoint_and_pam_checks.py` | `results/p12_disjoint_and_pam_checks.json` | Table A2(A--C), Fig. 2(a) |
| `scripts/run_p12_disjoint_baselines_and_mlp.py` | `results/p12_disjoint_baselines_and_mlp.json` | Table A2(A), Table 3, Figs. 2(a), 3(b), 4 |
| `scripts/run_p12_disjoint_raindrop.py` | `results/p12_disjoint_raindrop.json` | Table A2(A), Fig. 2(a) |
| `scripts/run_supplementary_controls.py` | `results/supplementary_controls.json` | Appendix B (Table B2A--B), Figs. 3(b), 5(b) |
| `scripts/run_branchb_shuffle_and_normte.py` | `results/branchb_shuffle_and_normte.json` | Appendix B (Table B2A--B) |
| `scripts/official_baselines/*.py` | `results/official_baselines/*.json` | Appendix B (Table B3) |
| `scripts/plot_paper_figures.py` | Reads `./results/*` | Writes Figs. 1--5 to `./figures_reproduced/` |

## Public Datasets

To comply with dataset redistribution terms, raw data files are not included. Download the original public benchmarks from their official sources:

1. **PhysioNet Challenge 2012 (P12)**: <https://physionet.org/content/challenge-2012/> (preprocessed via the standard `mims-harvard/Raindrop` `P12data` scripts: `ParseData.py`, `IrregularSampling.py`, `remove_outliers.py`).
2. **PhysioNet Challenge 2019 (P19)**: <https://physionet.org/content/challenge-2019/> (whole-stay filtering $2 \le L \le 59$\,h as specified in Appendix A).
3. **PAMAP2**: <https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring> (subjects 101--108, non-overlapping 6\,s windows $T=600$, 60\% uniform observation mask).

## CPU Verification

Run the built-in synthetic-data smoke checks and regenerate all five figures from `./results/` without downloading datasets:

```bash
pip install -r requirements.txt
python scripts/run_supplementary_controls.py --smoke_test
python scripts/run_branchb_shuffle_and_normte.py --smoke_test
python scripts/plot_paper_figures.py
```

Figures (`fig1`--`fig5` in `.pdf` and `.png`) are written to `./figures_reproduced/`.

## Full GPU Reproduction

Experiments were run in PyTorch on a single NVIDIA Tesla T4 GPU (16 GB VRAM) using FP16 mixed precision for backbone layers, FP32 accumulation for Branch B moment descriptors, and fold seeds `{43, 44, 45, 46, 47}`:

```bash
# Main benchmark suite (P12 official splits, P19, PAM-NoOverlap, 8-fold LOSO PAM, feature ablations, sensor dropout)
python scripts/run_main_benchmarks.py --data_root ./data > main_benchmarks_log.txt

# Record-disjoint P12, PAM LR probe, and second mask seed
python scripts/run_p12_disjoint_and_pam_checks.py --data_root ./data --out_dir ./out_p12_disjoint

# Record-disjoint P12 extensions (capacity-matched Warpformer, t-PatchGNN, 9-D MLPs, Raindrop)
python scripts/run_p12_disjoint_baselines_and_mlp.py --data_root ./data --out_dir ./out_p12_baselines
python scripts/run_p12_disjoint_raindrop.py --data_root ./data --out_dir ./out_p12_raindrop

# Supplementary T4 controls (Appendix B, Table B2 & Fig. 5b)
python scripts/run_supplementary_controls.py --blocks 1,2,3,4,5 --data_root ./data --out_dir ./out_supplementary_controls
python scripts/run_branchb_shuffle_and_normte.py --data_root ./data --out_dir ./out_branchb_controls
```

## Official External Repository Verification (Table B3)

The `scripts/official_baselines/` scripts reproduce direct verification against all six official upstream repositories on the identical record-disjoint PhysioNet 2012 5-fold splits ($N_{\text{oof}}=11{,}988$, fold-internal train-only standardization, integer seeds `{43..47}`, 20 epochs, inverse-prevalence weighted loss, validation-AUROC selection on a single Tesla T4 16 GB):

| Baseline | Upstream Repository & Pinned Commit | Runner Script | Result JSON |
| :--- | :--- | :--- | :--- |
| `Warpformer` | `imJiawen/Warpformer` @ `377d64d` | `scripts/official_baselines/run_official_warpformer_raindrop.py` | `results/official_baselines/official_baselines_results.json` |
| `Raindrop_v2` | `mims-harvard/Raindrop` @ `892eb57` | `scripts/official_baselines/run_official_warpformer_raindrop.py` | `results/official_baselines/official_baselines_results.json` |
| `t-PatchGNN` | `usail-hkust/t-PatchGNN` @ `939e0f5` | `scripts/official_baselines/run_official_tpatchgnn.py` | `results/official_baselines/official_tpatchgnn_results.json` |
| `TimeCHEAT` | `Alrash/TimeCHEAT` @ `2070bfc` | `scripts/official_baselines/run_official_timecheat.py` | `results/official_baselines/official_remaining_results.json` |
| `Hi-Patch` | `qianlima-lab/Hi-Patch` @ `ae3cb7c` | `scripts/official_baselines/run_official_hipatch.py` | `results/official_baselines/official_hipatch_seft_results.json` |
| `SeFT` | `BorgwardtLab/Set_Functions_for_Time_Series` @ `6abd69c` | `scripts/official_baselines/run_official_seft.py` | `results/official_baselines/official_seft_results.json` |

Each script was executed standalone on Kaggle Tesla T4 (cloning the upstream repository at the pinned SHA inside the working runtime; installing `reformer_pytorch` for `t-PatchGNN`, using `torch_geometric.utils.scatter` in place of compiled `torch_scatter` for `Raindrop_v2`/`Hi-Patch`, and running `SeFT` under TensorFlow 2.21 + `tf-keras` with `seft/models/__init__.py` skipping legacy TF1 `phased_lstm.py`).

## License

Released under the [MIT License](LICENSE).
