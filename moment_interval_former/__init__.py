"""MomentIntervalFormer package for irregular physiological time-series classification."""

from .stats import (
    holm_bonferroni,
    nadeau_bengio_corrected_t,
    paired_test_summary,
    summarize_folds,
)

_MODEL_EXPORTS = {"ContinuousTimeEncoding", "MomentIntervalFormer"}
_TRAINING_EXPORTS = {
    "count_params",
    "eval_preds",
    "load_json",
    "paired_bootstrap_pvalue",
    "save_json",
    "seed_everything",
    "train_one_fold",
}


def __getattr__(name):
    if name in _MODEL_EXPORTS:
        from . import model

        return getattr(model, name)
    if name in _TRAINING_EXPORTS:
        from . import training

        return getattr(training, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ContinuousTimeEncoding",
    "MomentIntervalFormer",
    "seed_everything",
    "count_params",
    "load_json",
    "save_json",
    "eval_preds",
    "train_one_fold",
    "summarize_folds",
    "paired_test_summary",
    "nadeau_bengio_corrected_t",
    "holm_bonferroni",
    "paired_bootstrap_pvalue",
]
