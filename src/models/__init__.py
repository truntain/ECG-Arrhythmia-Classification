"""
Module 3 & 4: Huấn luyện, Tinh chỉnh siêu tham số và Đánh giá mô hình Học máy
- train_baseline.py: Huấn luyện 4 mô hình Baseline (k-NN, SVM, Random Forest, XGBoost)
- tune_and_evaluate.py: Hyperparameter Tuning (5-Fold Stratified CV), ROC-AUC & PR-AUC
"""
from src.models.train_baseline import (
    get_baseline_models,
    run_baseline_experiments,
    plot_confusion_matrices,
    plot_model_comparison_bars
)
from src.models.tune_and_evaluate import (
    run_tuning_pipeline,
    plot_roc_and_pr_curves,
    plot_tuned_confusion_matrices
)

__all__ = [
    "get_baseline_models",
    "run_baseline_experiments",
    "plot_confusion_matrices",
    "plot_model_comparison_bars",
    "run_tuning_pipeline",
    "plot_roc_and_pr_curves",
    "plot_tuned_confusion_matrices"
]
