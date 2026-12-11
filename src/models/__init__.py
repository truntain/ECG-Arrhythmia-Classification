"""
Module 3 & 4: Huấn luyện, Tinh chỉnh siêu tham số, Ablation Study và Đánh giá mô hình Học máy
- train_baseline.py: Huấn luyện 4 mô hình Baseline (k-NN, SVM, Random Forest, XGBoost)
- tune_and_evaluate.py: Hyperparameter Tuning (5-Fold Stratified CV), ROC-AUC & PR-AUC
- ablation_study.py: Nghiên cứu đối chứng (PCA vs No-PCA, Imbalance) & Feature Importance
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
from src.models.ablation_study import (
    run_ablation_pca,
    run_ablation_imbalance,
    plot_ablation_comparison,
    run_feature_importance
)

__all__ = [
    "get_baseline_models",
    "run_baseline_experiments",
    "plot_confusion_matrices",
    "plot_model_comparison_bars",
    "run_tuning_pipeline",
    "plot_roc_and_pr_curves",
    "plot_tuned_confusion_matrices",
    "run_ablation_pca",
    "run_ablation_imbalance",
    "plot_ablation_comparison",
    "run_feature_importance"
]
