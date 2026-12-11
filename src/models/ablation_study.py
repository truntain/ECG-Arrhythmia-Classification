"""
Module 4 (Bổ sung): Nghiên cứu Đối chứng (Ablation Study) & Độ quan trọng Đặc trưng (Feature Importance)
Phụ trách: Nguyễn Sỹ Vinh (20235875) — Nhánh `Vinh`

Đầu vào:
  - `data/processed/train_test_features.npz`:
      + X_train (63,000 x 26), y_train (63,000,) — PCA + Hybrid SMOTE
      + X_test (20,139 x 26), y_test (20,139,)
      + X_train_pca_unbalanced (80,555 x 26), y_train_unbalanced (80,555,)
      + X_train_scaled_no_pca (80,555 x 59), X_test_scaled_no_pca (20,139 x 59)
      + feature_names (59,)

Các thí nghiệm:
  1. PCA (26D) vs. No-PCA (59D) trên 4 mô hình Baseline (k-NN, SVM, Random Forest, XGBoost)
     -> Xuất `results/ablation_pca.csv`
  2. So sánh 4 kỹ thuật xử lý mất cân bằng lớp trên mô hình mạnh nhất (XGBoost):
     (1) Không cân bằng, (2) Class Weight Balanced, (3) SMOTE thuần, (4) Hybrid SMOTE + RUS
     -> Xuất `results/ablation_imbalance.csv` & `results/fig9_ablation_comparison.png`
  3. Phân tích độ quan trọng đặc trưng (Feature Importance - Top 15 trên 59 đặc trưng gốc):
     -> Xuất `results/feature_importance_top15.csv` & `results/fig10_feature_importance.png`

Chạy lệnh:
  python src/models/ablation_study.py --dry-run
  python src/models/ablation_study.py --exp pca
  python src/models/ablation_study.py --exp imbalance
  python src/models/ablation_study.py --exp importance
  python src/models/ablation_study.py --exp all
"""
import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.utils.class_weight import compute_sample_weight

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT_DIR))

from src.config import DATA_PROCESSED_DIR, ID_TO_LABEL, RANDOM_SEED, RESULTS_DIR
from src.features.dimensionality_imbalance import balance_training_data_smote
from src.models.train_baseline import get_baseline_models


def load_ablation_data(
    input_npz: Path = DATA_PROCESSED_DIR / "train_test_features.npz",
) -> Dict[str, np.ndarray]:
    """Đọc toàn bộ các mảng cần thiết từ `train_test_features.npz`."""
    if not input_npz.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file dữ liệu: {input_npz}. "
            "Hãy tải từ GitHub Releases hoặc chạy `python src/features/run_features.py`."
        )

    raw = np.load(input_npz, allow_pickle=True)
    required_keys = [
        "X_train",
        "y_train",
        "X_test",
        "y_test",
        "X_train_pca_unbalanced",
        "y_train_unbalanced",
        "X_train_scaled_no_pca",
        "X_test_scaled_no_pca",
        "feature_names",
    ]
    missing = [k for k in required_keys if k not in raw.files]
    if missing:
        raise KeyError(f"File {input_npz} bị thiếu các khóa bắt buộc: {missing}")

    data = {k: raw[k] for k in required_keys}
    data["feature_names"] = [str(name) for name in raw["feature_names"]]
    return data


def evaluate_model(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> Tuple[object, Dict[str, float]]:
    """Huấn luyện, đo thời gian Train/Inference và tính đầy đủ các chỉ số đánh giá."""
    clf = clone(model)

    t0 = time.perf_counter()
    if sample_weight is not None:
        clf.fit(X_train, y_train, sample_weight=sample_weight)
    else:
        clf.fit(X_train, y_train)
    train_time_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = clf.predict(X_test)
    pred_time_s = time.perf_counter() - t1
    infer_ms_per_1k = (pred_time_s / len(X_test)) * 1000.0 * 1000.0

    acc = accuracy_score(y_test, y_pred) * 100.0
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0) * 100.0
    weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100.0
    macro_recall = recall_score(y_test, y_pred, average="macro", zero_division=0) * 100.0
    per_class_f1 = f1_score(
        y_test, y_pred, labels=[0, 1, 2, 3, 4], average=None, zero_division=0
    ) * 100.0

    metrics = {
        "Accuracy (%)": round(acc, 2),
        "Macro F1 (%)": round(macro_f1, 2),
        "Weighted F1 (%)": round(weighted_f1, 2),
        "Macro Recall (%)": round(macro_recall, 2),
        "F1_N (%)": round(float(per_class_f1[0]), 2),
        "F1_S (%)": round(float(per_class_f1[1]), 2),
        "F1_V (%)": round(float(per_class_f1[2]), 2),
        "F1_F (%)": round(float(per_class_f1[3]), 2),
        "F1_Q (%)": round(float(per_class_f1[4]), 2),
        "Train Time (s)": round(train_time_s, 2),
        "Inference Time (ms/1k beats)": round(infer_ms_per_1k, 2),
    }
    return clf, metrics


def get_balanced_no_pca(data: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Áp dụng cùng chiến lược Hybrid SMOTE + RUS cho tập 59 đặc trưng gốc (No-PCA)."""
    return balance_training_data_smote(
        data["X_train_scaled_no_pca"],
        data["y_train_unbalanced"],
        majority_cap=25000,
        random_state=RANDOM_SEED,
    )


def run_ablation_pca(
    data: Dict[str, np.ndarray],
    save_csv: Path = RESULTS_DIR / "ablation_pca.csv",
) -> pd.DataFrame:
    """
    Thí nghiệm 1: Đối chứng PCA (26 chiều) vs. No-PCA (59 đặc trưng gốc)
    trên cả 4 mô hình Baseline với cùng chiến lược cân bằng Hybrid SMOTE + RUS.
    """
    print("\n" + "=" * 72)
    print("THÍ NGHIỆM 1: ĐỐI CHỨNG PCA (26 CHIỀU) VS. NO-PCA (59 ĐẶC TRƯNG GỐC)")
    print("=" * 72)

    X_train_no_pca_bal, y_train_no_pca_bal = get_balanced_no_pca(data)
    models = get_baseline_models()

    settings = [
        (
            "PCA (26D)",
            data["X_train"].shape[1],
            data["X_train"],
            data["y_train"],
            data["X_test"],
            data["y_test"],
        ),
        (
            "No-PCA (59D)",
            X_train_no_pca_bal.shape[1],
            X_train_no_pca_bal,
            y_train_no_pca_bal,
            data["X_test_scaled_no_pca"],
            data["y_test"],
        ),
    ]

    rows = []
    for model_name, model in models.items():
        for setting_name, n_feats, X_tr, y_tr, X_te, y_te in settings:
            print(f"-> Đang chạy {model_name:<15} | {setting_name:<12} ({X_tr.shape[0]:,} x {n_feats})...")
            _, metrics = evaluate_model(model, X_tr, y_tr, X_te, y_te)
            row = {
                "Model": model_name,
                "Setting": setting_name,
                "Num Features": n_feats,
                **metrics,
            }
            rows.append(row)
            print(
                f"   Acc={metrics['Accuracy (%)']:.2f}% | Macro F1={metrics['Macro F1 (%)']:.2f}% | "
                f"Train={metrics['Train Time (s)']:.2f}s | Infer={metrics['Inference Time (ms/1k beats)']:.2f} ms/1k"
            )

    df_pca = pd.DataFrame(rows)
    save_csv.parent.mkdir(parents=True, exist_ok=True)
    df_pca.to_csv(save_csv, index=False, encoding="utf-8-sig")
    print(f"\n[OK] Đã lưu bảng đối chứng PCA tại: {save_csv}")
    return df_pca


def run_ablation_imbalance(
    data: Dict[str, np.ndarray],
    save_csv: Path = RESULTS_DIR / "ablation_imbalance.csv",
) -> pd.DataFrame:
    """
    Thí nghiệm 2: So sánh 4 kỹ thuật xử lý mất cân bằng lớp trên mô hình mạnh nhất (XGBoost):
      1. Unbalanced (Raw)
      2. Class Weight (Balanced)
      3. Pure SMOTE
      4. Hybrid SMOTE + RUS (Proposed)
    """
    print("\n" + "=" * 72)
    print("THÍ NGHIỆM 2: ĐỐI CHỨNG 4 KỸ THUẬT XỬ LÝ MẤT CÂN BẰNG LỚP (XGBOOST)")
    print("=" * 72)

    xgb_model = get_baseline_models()["XGBoost"]
    X_unbal = data["X_train_pca_unbalanced"]
    y_unbal = data["y_train_unbalanced"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    # 1. Unbalanced (Raw)
    scenarios = [
        ("Unbalanced (Raw)", X_unbal, y_unbal, None),
    ]

    # 2. Class Weight (Balanced) via sample_weight
    sw_balanced = compute_sample_weight(class_weight="balanced", y=y_unbal)
    scenarios.append(("Class Weight (Balanced)", X_unbal, y_unbal, sw_balanced))

    # 3. Pure SMOTE (oversample all minority classes up to majority class N)
    _, counts = np.unique(y_unbal, return_counts=True)
    k_neighbors = max(1, min(5, int(np.min(counts)) - 1))
    print(f"-> Đang sinh mẫu Pure SMOTE (k_neighbors={k_neighbors})...")
    smote_pure = SMOTE(k_neighbors=k_neighbors, random_state=RANDOM_SEED)
    X_smote_pure, y_smote_pure = smote_pure.fit_resample(X_unbal, y_unbal)
    scenarios.append(
        ("Pure SMOTE", X_smote_pure.astype(np.float32), y_smote_pure.astype(np.int64), None)
    )

    # 4. Hybrid SMOTE + RandomUnderSampler (Proposed)
    scenarios.append(("Hybrid SMOTE + RUS (Proposed)", data["X_train"], data["y_train"], None))

    rows = []
    for strategy_name, X_tr, y_tr, sw in scenarios:
        print(f"-> Đang huấn luyện XGBoost | {strategy_name} (n_train={len(y_tr):,})...")
        _, metrics = evaluate_model(xgb_model, X_tr, y_tr, X_test, y_test, sample_weight=sw)
        row = {
            "Strategy": strategy_name,
            "Train Samples": int(len(y_tr)),
            **metrics,
        }
        rows.append(row)
        print(
            f"   Acc={metrics['Accuracy (%)']:.2f}% | Macro F1={metrics['Macro F1 (%)']:.2f}% | "
            f"F1(S/V/F/Q)={metrics['F1_S (%)']:.1f}/{metrics['F1_V (%)']:.1f}/"
            f"{metrics['F1_F (%)']:.1f}/{metrics['F1_Q (%)']:.1f}% | Train={metrics['Train Time (s)']:.2f}s"
        )

    df_imb = pd.DataFrame(rows)
    save_csv.parent.mkdir(parents=True, exist_ok=True)
    df_imb.to_csv(save_csv, index=False, encoding="utf-8-sig")
    print(f"\n[OK] Đã lưu bảng đối chứng Imbalance tại: {save_csv}")
    return df_imb


def plot_ablation_comparison(
    df_imb: pd.DataFrame,
    df_pca: Optional[pd.DataFrame] = None,
    save_path: Path = RESULTS_DIR / "fig9_ablation_comparison.png",
) -> None:
    """
    Vẽ biểu đồ `results/fig9_ablation_comparison.png` (300 DPI):
      - Panel A (Trái): So sánh PCA (26D) vs. No-PCA (59D) về Macro F1 & thời gian huấn luyện.
      - Panel B (Phải): So sánh 4 kỹ thuật xử lý mất cân bằng lớp trên XGBoost (Accuracy, Macro F1 & F1 lớp hiếm).
    """
    plt.rcParams.update({"font.size": 10})
    has_pca = df_pca is not None and not df_pca.empty

    if has_pca:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=300)
    else:
        fig, ax2 = plt.subplots(1, 1, figsize=(9.0, 6.0), dpi=300)
        ax1 = None

    # --- Panel A: PCA vs No-PCA ---
    if has_pca and ax1 is not None:
        models_order = list(dict.fromkeys(df_pca["Model"].tolist()))
        pca_vals = [
            df_pca[(df_pca["Model"] == m) & (df_pca["Setting"] == "PCA (26D)")]["Macro F1 (%)"].iloc[0]
            for m in models_order
        ]
        nopca_vals = [
            df_pca[(df_pca["Model"] == m) & (df_pca["Setting"] == "No-PCA (59D)")]["Macro F1 (%)"].iloc[0]
            for m in models_order
        ]
        pca_time = [
            df_pca[(df_pca["Model"] == m) & (df_pca["Setting"] == "PCA (26D)")]["Train Time (s)"].iloc[0]
            for m in models_order
        ]
        nopca_time = [
            df_pca[(df_pca["Model"] == m) & (df_pca["Setting"] == "No-PCA (59D)")]["Train Time (s)"].iloc[0]
            for m in models_order
        ]

        x = np.arange(len(models_order))
        w = 0.36
        b1 = ax1.bar(x - w / 2, pca_vals, w, label="PCA (26D)", color="#2563EB", edgecolor="white")
        b2 = ax1.bar(x + w / 2, nopca_vals, w, label="No-PCA (59D)", color="#94A3B8", edgecolor="white")

        for bar, t_sec in zip(b1, pca_time):
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.8,
                f"{h:.1f}%\n({t_sec:.1f}s)",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#1E3A8A",
            )
        for bar, t_sec in zip(b2, nopca_time):
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.8,
                f"{h:.1f}%\n({t_sec:.1f}s)",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#334155",
            )

        ax1.set_xticks(x)
        ax1.set_xticklabels(models_order, fontweight="bold")
        ax1.set_ylabel("Macro F1-Score (%)")
        ax1.set_ylim(0, 105)
        ax1.set_title("(a) Ablation PCA (26D) vs. No-PCA (59D)\n(Kèm thời gian huấn luyện)", fontweight="bold", pad=12)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.legend(loc="lower right", frameon=True)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

    # --- Panel B: 4 Imbalance Strategies ---
    short_labels = [
        s.replace("Unbalanced (Raw)", "Unbalanced\n(Raw)")
        .replace("Class Weight (Balanced)", "Class Weight\n(Balanced)")
        .replace("Pure SMOTE", "Pure\nSMOTE")
        .replace("Hybrid SMOTE + RUS (Proposed)", "Hybrid SMOTE\n+ RUS (Proposed)")
        for s in df_imb["Strategy"].tolist()
    ]
    x2 = np.arange(len(short_labels))
    w2 = 0.25

    acc_vals = df_imb["Accuracy (%)"].values
    mf1_vals = df_imb["Macro F1 (%)"].values
    mrec_vals = df_imb["Macro Recall (%)"].values

    bars_acc = ax2.bar(x2 - w2, acc_vals, w2, label="Accuracy (%)", color="#0EA5E9", edgecolor="white")
    bars_mf1 = ax2.bar(x2, mf1_vals, w2, label="Macro F1 (%)", color="#F97316", edgecolor="white")
    bars_rec = ax2.bar(x2 + w2, mrec_vals, w2, label="Macro Recall (%)", color="#10B981", edgecolor="white")

    for bars, color in [(bars_acc, "#0369A1"), (bars_mf1, "#C2410C"), (bars_rec, "#047857")]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.8,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=color,
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(short_labels, fontweight="bold")
    ax2.set_ylabel("Score (%)")
    ax2.set_ylim(0, 108)
    title_prefix = "(b) " if has_pca else ""
    ax2.set_title(
        f"{title_prefix}So sánh 4 Kỹ thuật Xử lý Mất cân bằng Lớp (XGBoost)",
        fontweight="bold",
        pad=12,
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Đã lưu biểu đồ Ablation Study tại: {save_path}")


def _classify_feature_group(feature_name: str) -> str:
    """Phân loại 59 đặc trưng gốc vào 3 nhóm y sinh: R-R Interval, Morphology, Wavelet (db4)."""
    if feature_name.startswith("rr_"):
        return "R-R Interval (Nhịp)"
    if feature_name.startswith("morph_"):
        return "Hình thái sóng (QRS/T)"
    return "Wavelet (DWT db4)"


def run_feature_importance(
    data: Dict[str, np.ndarray],
    top_k: int = 15,
    save_csv: Path = RESULTS_DIR / "feature_importance_top15.csv",
    save_fig: Path = RESULTS_DIR / "fig10_feature_importance.png",
) -> pd.DataFrame:
    """
    Thí nghiệm 3: Phân tích độ quan trọng đặc trưng (Feature Importance) trên 59 đặc trưng gốc.
    Huấn luyện XGBoost (chính) và Random Forest (đối chiếu), vẽ Top 15 đặc trưng quan trọng nhất.
    """
    print("\n" + "=" * 72)
    print("THÍ NGHIỆM 3: PHÂN TÍCH ĐỘ QUAN TRỌNG ĐẶC TRƯNG (TOP 15 / 59 ĐẶC TRƯNG GỐC)")
    print("=" * 72)

    X_train_no_pca_bal, y_train_no_pca_bal = get_balanced_no_pca(data)
    X_test_no_pca = data["X_test_scaled_no_pca"]
    y_test = data["y_test"]
    feature_names = data["feature_names"]

    models = get_baseline_models()
    print("-> Đang huấn luyện XGBoost trên 59 đặc trưng gốc...")
    xgb_clf, xgb_metrics = evaluate_model(
        models["XGBoost"], X_train_no_pca_bal, y_train_no_pca_bal, X_test_no_pca, y_test
    )
    print(f"   XGBoost (59D): Acc={xgb_metrics['Accuracy (%)']:.2f}%, Macro F1={xgb_metrics['Macro F1 (%)']:.2f}%")

    print("-> Đang huấn luyện Random Forest trên 59 đặc trưng gốc (đối chiếu)...")
    rf_clf, rf_metrics = evaluate_model(
        models["Random Forest"], X_train_no_pca_bal, y_train_no_pca_bal, X_test_no_pca, y_test
    )
    print(f"   Random Forest (59D): Acc={rf_metrics['Accuracy (%)']:.2f}%, Macro F1={rf_metrics['Macro F1 (%)']:.2f}%")

    df_fi = pd.DataFrame(
        {
            "Feature": feature_names,
            "Group": [_classify_feature_group(f) for f in feature_names],
            "XGBoost Importance": xgb_clf.feature_importances_,
            "Random Forest Importance": rf_clf.feature_importances_,
        }
    )
    df_fi = df_fi.sort_values("XGBoost Importance", ascending=False).reset_index(drop=True)
    df_fi["Rank"] = np.arange(1, len(df_fi) + 1)
    df_top = df_fi.head(top_k)[["Rank", "Feature", "Group", "XGBoost Importance", "Random Forest Importance"]]

    save_csv.parent.mkdir(parents=True, exist_ok=True)
    df_top.to_csv(save_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] Đã lưu bảng Top {top_k} đặc trưng tại: {save_csv}")

    # Vẽ biểu đồ cột ngang Top 15 phân màu theo nhóm đặc trưng
    group_colors = {
        "R-R Interval (Nhịp)": "#EF4444",
        "Hình thái sóng (QRS/T)": "#2563EB",
        "Wavelet (DWT db4)": "#10B981",
    }

    df_plot = df_top.iloc[::-1].reset_index(drop=True)
    colors = [group_colors[g] for g in df_plot["Group"]]

    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=300)
    bars = ax.barh(df_plot["Feature"], df_plot["XGBoost Importance"], color=colors, edgecolor="white", height=0.72)

    max_val = float(df_plot["XGBoost Importance"].max())
    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.4f}",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color="#1E293B",
        )

    from matplotlib.patches import Patch

    legend_handles = [Patch(facecolor=c, label=g) for g, c in group_colors.items()]
    ax.legend(handles=legend_handles, title="Nhóm đặc trưng ECG", loc="lower right", frameon=True)

    ax.set_xlabel("Độ quan trọng đặc trưng (XGBoost Gain/Importance)", fontweight="bold")
    ax.set_ylabel("Tên đặc trưng gốc (59 đặc trưng)", fontweight="bold")
    ax.set_title(
        f"Top {top_k} Đặc trưng Quan trọng nhất trong Phân loại Rối loạn Nhịp tim ECG",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlim(0, max_val * 1.16)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(save_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Đã lưu biểu đồ Feature Importance tại: {save_fig}")
    return df_top


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ablation Study (PCA & Imbalance) và Feature Importance cho dự án ECG Group 27."
    )
    parser.add_argument(
        "--exp",
        type=str,
        choices=["all", "pca", "imbalance", "importance"],
        default="all",
        help="Chọn thí nghiệm cần chạy (mặc định: all).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ kiểm tra load dữ liệu và cấu hình mà không huấn luyện mô hình.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_ablation_data()

    print("=== ĐÃ LOAD DỮ LIỆU ABLATION STUDY THÀNH CÔNG ===")
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            print(f"  - {k:<24}: shape={v.shape}, dtype={v.dtype}")
        else:
            print(f"  - {k:<24}: len={len(v)}")

    if args.dry_run:
        print("\n[DRY-RUN OK] Khung script và dữ liệu đã sẵn sàng!")
        return

    df_pca = None
    if args.exp in ("all", "pca"):
        df_pca = run_ablation_pca(data)

    if args.exp in ("all", "imbalance"):
        if df_pca is None and (RESULTS_DIR / "ablation_pca.csv").exists():
            df_pca = pd.read_csv(RESULTS_DIR / "ablation_pca.csv")
        df_imb = run_ablation_imbalance(data)
        plot_ablation_comparison(df_imb=df_imb, df_pca=df_pca)

    if args.exp in ("all", "importance"):
        run_feature_importance(data)


if __name__ == "__main__":
    main()
