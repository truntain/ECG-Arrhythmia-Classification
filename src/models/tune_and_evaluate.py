"""
Module 3 & 4 (Nâng cao): Tinh chỉnh Siêu tham số (Hyperparameter Tuning - 5-Fold Stratified CV)
& Đánh giá chuyên sâu (ROC-AUC, PR-AUC, Confusion Matrix tối ưu)
Phụ trách: Trương Thế Thành (20235835) - Nhánh `Thanh`

Quy trình thực hiện:
1. Nạp dữ liệu chuẩn từ `data/processed/train_test_features.npz` (X_train: 63,000 x 26, X_test: 20,139 x 26).
2. Thực hiện tinh chỉnh siêu tham số tối ưu theo hàm mục tiêu `f1_macro` sử dụng `StratifiedKFold(n_splits=5)`
   cho cả 4 mô hình: k-NN, SVM (RBF), Random Forest và XGBoost.
3. Tái huấn luyện (refit) từng mô hình với bộ siêu tham số tốt nhất trên TOÀN BỘ 63,000 mẫu tập Train
   và đánh giá độc lập trên 20,139 mẫu tập Test thực tế.
4. Xuất kết quả bàn giao vào `results/` và `saved_models/`:
   - `results/tuning_comparison.csv`: Bảng so sánh chi tiết Baseline vs. Tuned (Accuracy, Macro F1, Delta, Time, Best Params).
   - `results/tuned_per_class_f1.csv`: Bảng F1-Score chi tiết trên từng lớp AAMI (N, S, V, F, Q) sau Tuning.
   - `results/fig11_roc_pr_curves.png`: Đường cong Multi-class ROC-AUC & Precision-Recall (PR-AUC) của mô hình tốt nhất.
   - `results/fig12_tuned_cm.png`: Ma trận nhầm lẫn (5x5) của cả 4 mô hình sau Tuning.
   - `saved_models/best_model.joblib`: Cập nhật mô hình tối ưu nhất cho Đào Trọng Công tích hợp vào Streamlit UI.

Chạy lệnh:
  python src/models/tune_and_evaluate.py
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import StratifiedKFold, GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT_DIR))

from src.config import (
    DATA_PROCESSED_DIR,
    SAVED_MODELS_DIR,
    RESULTS_DIR,
    ID_TO_LABEL,
    RANDOM_SEED
)


def tune_knn(X_train: np.ndarray, y_train: np.ndarray, cv: StratifiedKFold):
    """Tinh chỉnh k-NN bằng GridSearchCV (5-Fold Stratified CV trên 25,000 mẫu phân tầng, refit trên 63,000 mẫu)."""
    X_sub, _, y_sub, _ = train_test_split(
        X_train, y_train, train_size=25000, stratify=y_train, random_state=RANDOM_SEED
    )
    param_grid = {
        "n_neighbors": [3, 5, 7],
        "metric": ["manhattan", "euclidean"],
        "weights": ["distance"]
    }
    search = GridSearchCV(
        estimator=KNeighborsClassifier(n_jobs=-1),
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=1,
        refit=False,
        verbose=0
    )
    search.fit(X_sub, y_sub)
    best_params = search.best_params_
    best_model = KNeighborsClassifier(**best_params, n_jobs=-1)
    return best_model, best_params, search.best_score_ * 100.0


def tune_svm(X_train: np.ndarray, y_train: np.ndarray, cv: StratifiedKFold):
    """
    Tinh chỉnh SVM (RBF Kernel) bằng GridSearchCV (5-Fold Stratified CV).
    Do độ phức tạp SVM bậc hai O(N^2), quá trình CV chọn lưới (C, gamma) được thực hiện
    trên tập con phân tầng 12,000 mẫu đại diện, sau đó refit mô hình tốt nhất trên toàn bộ 63,000 mẫu.
    """
    X_sub, _, y_sub, _ = train_test_split(
        X_train, y_train, train_size=12000, stratify=y_train, random_state=RANDOM_SEED
    )
    param_grid = {
        "C": [5.0, 20.0, 50.0],
        "gamma": ["scale", 0.05],
        "kernel": ["rbf"]
    }
    search = GridSearchCV(
        estimator=SVC(random_state=RANDOM_SEED),
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=False,
        verbose=0
    )
    search.fit(X_sub, y_sub)
    best_params = search.best_params_
    best_model = SVC(**best_params, random_state=RANDOM_SEED)
    return best_model, best_params, search.best_score_ * 100.0


def tune_random_forest(X_train: np.ndarray, y_train: np.ndarray, cv: StratifiedKFold):
    """Tinh chỉnh Random Forest bằng RandomizedSearchCV (5-Fold Stratified CV trên 25,000 mẫu phân tầng)."""
    X_sub, _, y_sub, _ = train_test_split(
        X_train, y_train, train_size=25000, stratify=y_train, random_state=RANDOM_SEED
    )
    param_dist = {
        "n_estimators": [200, 300],
        "max_depth": [None, 24, 32],
        "min_samples_split": [2, 4],
        "min_samples_leaf": [1, 2],
        "max_features": ["sqrt", 0.4]
    }
    search = RandomizedSearchCV(
        estimator=RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=-1),
        param_distributions=param_dist,
        n_iter=6,
        scoring="f1_macro",
        cv=cv,
        n_jobs=1,
        random_state=RANDOM_SEED,
        refit=False,
        verbose=0
    )
    search.fit(X_sub, y_sub)
    best_params = search.best_params_
    best_model = RandomForestClassifier(**best_params, random_state=RANDOM_SEED, n_jobs=-1)
    return best_model, best_params, search.best_score_ * 100.0


def tune_xgboost(X_train: np.ndarray, y_train: np.ndarray, cv: StratifiedKFold):
    """Tinh chỉnh XGBoost (hist) bằng RandomizedSearchCV (5-Fold Stratified CV trên 30,000 mẫu phân tầng)."""
    X_sub, _, y_sub, _ = train_test_split(
        X_train, y_train, train_size=30000, stratify=y_train, random_state=RANDOM_SEED
    )
    param_dist = {
        "n_estimators": [300, 450, 550],
        "max_depth": [6, 8, 10],
        "learning_rate": [0.05, 0.1, 0.15],
        "subsample": [0.8, 0.9],
        "colsample_bytree": [0.8, 0.9],
        "reg_lambda": [1.0, 3.0],
        "min_child_weight": [1, 3]
    }
    search = RandomizedSearchCV(
        estimator=XGBClassifier(
            tree_method="hist",
            eval_metric="mlogloss",
            random_state=RANDOM_SEED,
            n_jobs=-1
        ),
        param_distributions=param_dist,
        n_iter=8,
        scoring="f1_macro",
        cv=cv,
        n_jobs=1,
        random_state=RANDOM_SEED,
        refit=False,
        verbose=0
    )
    search.fit(X_sub, y_sub)
    best_params = search.best_params_
    best_model = XGBClassifier(
        **best_params,
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=RANDOM_SEED,
        n_jobs=-1
    )
    return best_model, best_params, search.best_score_ * 100.0


def plot_roc_and_pr_curves(
    model_name: str,
    y_test: np.ndarray,
    y_proba: np.ndarray,
    save_path: Path = RESULTS_DIR / "fig11_roc_pr_curves.png"
):
    """Vẽ đường cong Multi-class ROC-AUC (One-vs-Rest) và Precision-Recall Curve (PR-AUC) cho 5 lớp AAMI."""
    classes = [0, 1, 2, 3, 4]
    class_names = [ID_TO_LABEL[c] for c in classes]
    colors = ["#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#7f7f7f"]
    y_test_bin = label_binarize(y_test, classes=classes)

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=300)

    # --- Subplot 1: Multi-class ROC Curve ---
    roc_aucs = []
    for i, (cls_name, color) in enumerate(zip(class_names, colors)):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        roc_aucs.append(roc_auc)
        axes[0].plot(
            fpr, tpr, color=color, linewidth=2.0,
            label=f"Lớp {cls_name} (AUC = {roc_auc:.4f})"
        )

    macro_roc_auc = float(np.mean(roc_aucs))
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6, label="Ngẫu nhiên (AUC = 0.50)")
    axes[0].set_title(
        f"Đường cong ROC đa lớp (One-vs-Rest) - {model_name}\nMacro ROC-AUC = {macro_roc_auc:.4f}",
        fontsize=11, fontweight="bold"
    )
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10)
    axes[0].set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=10)
    axes[0].set_xlim([-0.01, 1.01])
    axes[0].set_ylim([-0.01, 1.03])
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower right", fontsize=9)

    # --- Subplot 2: Multi-class Precision-Recall Curve ---
    aps = []
    for i, (cls_name, color) in enumerate(zip(class_names, colors)):
        prec, rec, _ = precision_recall_curve(y_test_bin[:, i], y_proba[:, i])
        ap = average_precision_score(y_test_bin[:, i], y_proba[:, i])
        aps.append(ap)
        axes[1].plot(
            rec, prec, color=color, linewidth=2.0,
            label=f"Lớp {cls_name} (AP = {ap:.4f})"
        )

    macro_ap = float(np.mean(aps))
    axes[1].set_title(
        f"Đường cong Precision-Recall (PR-AUC) - {model_name}\nMacro Average Precision = {macro_ap:.4f}",
        fontsize=11, fontweight="bold"
    )
    axes[1].set_xlabel("Recall (Độ nhạy)", fontsize=10)
    axes[1].set_ylabel("Precision (Độ chính xác dương)", fontsize=10)
    axes[1].set_xlim([-0.01, 1.01])
    axes[1].set_ylim([-0.01, 1.03])
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(loc="lower left", fontsize=9)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[+] Đã lưu biểu đồ Multi-class ROC-AUC & PR-AUC tại: {save_path}")
    return macro_roc_auc, macro_ap


def plot_tuned_confusion_matrices(
    cms_dict: dict,
    metrics_df: pd.DataFrame,
    save_path: Path = RESULTS_DIR / "fig12_tuned_cm.png"
):
    """Vẽ lưới 2x2 Confusion Matrix (5x5) cho cả 4 mô hình sau khi Hyperparameter Tuning."""
    class_labels = [ID_TO_LABEL[i] for i in range(5)]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5), dpi=300)
    axes = axes.flatten()

    for idx, (model_name, cm) in enumerate(cms_dict.items()):
        ax = axes[idx]
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_pct = cm / row_sums * 100.0

        annot_matrix = np.empty(cm.shape, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot_matrix[i, j] = f"{cm[i, j]:,d}\n({cm_pct[i, j]:.1f}%)"

        row_info = metrics_df[metrics_df["Model"] == model_name].iloc[0]
        acc = row_info["Tuned Accuracy (%)"]
        mf1 = row_info["Tuned Macro F1 (%)"]

        sns.heatmap(
            cm_pct,
            annot=annot_matrix,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            xticklabels=class_labels,
            yticklabels=class_labels,
            cbar=False,
            ax=ax,
            annot_kws={"size": 8.5, "weight": "bold"},
            linewidths=0.6,
            linecolor="lightgray"
        )
        ax.set_title(
            f"{model_name} (Tuned)  |  Accuracy: {acc:.2f}%  |  Macro F1: {mf1:.2f}%",
            fontsize=11,
            fontweight="bold",
            pad=8
        )
        ax.set_xlabel("Nhãn dự đoán (Predicted Class)", fontsize=9.5)
        ax.set_ylabel("Nhãn thực tế (True Class)", fontsize=9.5)

    plt.suptitle(
        "Ma trận nhầm lẫn (Confusion Matrix 5x5) của 4 Mô hình SAU Hyperparameter Tuning (20,139 nhịp Test)",
        fontsize=13,
        fontweight="bold",
        y=0.99
    )
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[+] Đã lưu biểu đồ Confusion Matrix sau Tuning tại: {save_path}")


def run_tuning_pipeline(
    features_npz: Path = DATA_PROCESSED_DIR / "train_test_features.npz",
    baseline_csv: Path = RESULTS_DIR / "model_comparison.csv"
):
    if not features_npz.exists():
        raise FileNotFoundError(f"Không tìm thấy {features_npz}. Hãy chạy Module 2 trước!")

    total_start = time.perf_counter()
    print("\n" + "=" * 84)
    print("HYPERPARAMETER TUNING (5-FOLD STRATIFIED CV) & ĐÁNH GIÁ CHUYÊN SÂU (ROC-AUC / PR-AUC)")
    print("=" * 84)

    data = np.load(features_npz)
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    print(f"[*] Dữ liệu nạp vào: X_train = {X_train.shape} | X_test = {X_test.shape}")

    # Nạp kết quả Baseline để so sánh trực tiếp
    baseline_map = {}
    if baseline_csv.exists():
        df_base = pd.read_csv(baseline_csv)
        for _, r in df_base.iterrows():
            baseline_map[r["Model"]] = {
                "acc": float(r["Accuracy (%)"]),
                "macro_f1": float(r["Macro F1 (%)"])
            }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    tuners = [
        ("k-NN", lambda: tune_knn(X_train, y_train, cv)),
        ("SVM (RBF)", lambda: tune_svm(X_train, y_train, cv)),
        ("Random Forest", lambda: tune_random_forest(X_train, y_train, cv)),
        ("XGBoost", lambda: tune_xgboost(X_train, y_train, cv))
    ]

    tuning_rows = []
    per_class_rows = []
    cms_dict = {}
    fitted_models = {}

    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    best_macro_f1 = -1.0
    best_model_name = None
    best_model_obj = None
    best_model_params = None

    for name, tune_fn in tuners:
        print(f"\n[*] Đang chạy 5-Fold CV Tuning cho: {name} ...")
        t_cv = time.perf_counter()
        model, best_params, cv_f1 = tune_fn()
        cv_time = time.perf_counter() - t_cv
        print(f"    -> CV hoàn tất trong {cv_time:.2f}s | Best CV Macro F1 = {cv_f1:.2f}% | Params = {best_params}")

        # Tái huấn luyện trên TOÀN BỘ 63,000 mẫu tập Train
        t_fit = time.perf_counter()
        model.fit(X_train, y_train)
        train_time_sec = time.perf_counter() - t_fit

        # Đánh giá trên toàn bộ 20,139 mẫu tập Test
        t_inf = time.perf_counter()
        y_pred = model.predict(X_test)
        infer_total_sec = time.perf_counter() - t_inf
        infer_ms_per_1k = (infer_total_sec / len(X_test)) * 1000.0 * 1000.0

        acc = accuracy_score(y_test, y_pred) * 100.0
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0) * 100.0
        weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100.0
        macro_rec = recall_score(y_test, y_pred, average="macro", zero_division=0) * 100.0
        f1_per_cls = f1_score(y_test, y_pred, average=None, labels=[0, 1, 2, 3, 4], zero_division=0) * 100.0
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3, 4])

        base_acc = baseline_map.get(name, {}).get("acc", np.nan)
        base_f1 = baseline_map.get(name, {}).get("macro_f1", np.nan)
        delta_f1 = (macro_f1 - base_f1) if not np.isnan(base_f1) else np.nan

        cms_dict[name] = cm
        fitted_models[name] = model

        tuning_rows.append({
            "Model": name,
            "Baseline Accuracy (%)": round(base_acc, 2) if not np.isnan(base_acc) else "-",
            "Tuned Accuracy (%)": round(acc, 2),
            "Baseline Macro F1 (%)": round(base_f1, 2) if not np.isnan(base_f1) else "-",
            "Tuned Macro F1 (%)": round(macro_f1, 2),
            "Delta Macro F1 (%)": round(delta_f1, 2) if not np.isnan(delta_f1) else "-",
            "Weighted F1 (%)": round(weighted_f1, 2),
            "Macro Recall (%)": round(macro_rec, 2),
            "CV Best F1 (%)": round(cv_f1, 2),
            "Train Time (s)": round(train_time_sec, 2),
            "Inference Time (ms/1k beats)": round(infer_ms_per_1k, 2),
            "Best Params": json.dumps(best_params)
        })

        per_class_rows.append({
            "Model": name,
            "F1_N (%)": round(f1_per_cls[0], 2),
            "F1_S (%)": round(f1_per_cls[1], 2),
            "F1_V (%)": round(f1_per_cls[2], 2),
            "F1_F (%)": round(f1_per_cls[3], 2),
            "F1_Q (%)": round(f1_per_cls[4], 2),
            "Mean_4_Main (N,S,V,F) (%)": round(float(np.mean(f1_per_cls[:4])), 2),
            "Macro_F1 (%)": round(macro_f1, 2)
        })

        print(
            f"    -> Test sau Tuning ({name}): Accuracy = {acc:.2f}% | Macro F1 = {macro_f1:.2f}% "
            f"(Delta = {delta_f1:+.2f}%) | Train = {train_time_sec:.2f}s | Infer = {infer_ms_per_1k:.2f} ms/1k"
        )
        print(
            f"       F1 từng lớp: N={f1_per_cls[0]:.2f}%, S={f1_per_cls[1]:.2f}%, "
            f"V={f1_per_cls[2]:.2f}%, F={f1_per_cls[3]:.2f}%, Q={f1_per_cls[4]:.2f}%"
        )

        # Lưu từng mô hình đã tinh chỉnh
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "")
        joblib.dump(model, SAVED_MODELS_DIR / f"tuned_{safe_name}_model.joblib")

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_model_name = name
            best_model_obj = model
            best_model_params = best_params

    # Lưu mô hình tốt nhất vào saved_models/best_model.joblib (bàn giao cho Đào Trọng Công làm Streamlit UI)
    joblib.dump(
        {
            "model_name": f"{best_model_name} (Tuned)",
            "model": best_model_obj,
            "macro_f1": best_macro_f1,
            "best_params": best_model_params
        },
        SAVED_MODELS_DIR / "best_model.joblib"
    )

    df_tuning = pd.DataFrame(tuning_rows)
    df_per_class = pd.DataFrame(per_class_rows)
    df_tuning.to_csv(RESULTS_DIR / "tuning_comparison.csv", index=False)
    df_per_class.to_csv(RESULTS_DIR / "tuned_per_class_f1.csv", index=False)

    # Vẽ Confusion Matrix cho cả 4 mô hình sau Tuning
    plot_tuned_confusion_matrices(cms_dict, df_tuning)

    # Vẽ đường cong ROC-AUC & PR-AUC cho mô hình xuất sắc nhất hỗ trợ predict_proba
    proba_model_name = best_model_name
    proba_model_obj = best_model_obj
    if not hasattr(proba_model_obj, "predict_proba"):
        # Nếu best model là SVM (không bật probability=True), dùng XGBoost/RF có Macro F1 cao nhất để vẽ ROC/PR
        for candidate in ["XGBoost", "Random Forest", "k-NN"]:
            if candidate in fitted_models:
                proba_model_name = candidate
                proba_model_obj = fitted_models[candidate]
                break

    y_proba = proba_model_obj.predict_proba(X_test)
    macro_roc_auc, macro_ap = plot_roc_and_pr_curves(
        model_name=f"{proba_model_name} (Tuned)",
        y_test=y_test,
        y_proba=y_proba
    )

    elapsed_total = time.perf_counter() - total_start
    print("\n" + "=" * 84)
    print("TỔNG KẾT HYPERPARAMETER TUNING (BASELINE VS. TUNED TRÊN 20,139 NHỊP TEST)")
    print("=" * 84)
    display_cols = [
        "Model", "Baseline Accuracy (%)", "Tuned Accuracy (%)",
        "Baseline Macro F1 (%)", "Tuned Macro F1 (%)", "Delta Macro F1 (%)",
        "Train Time (s)", "Inference Time (ms/1k beats)"
    ]
    print(df_tuning[display_cols].to_string(index=False))
    print("\n--- F1-SCORE CHI TIẾT TỪNG LỚP AAMI SAU TUNING ---")
    print(df_per_class.to_string(index=False))
    print(f"\n[*] Mô hình tối ưu nhất : {best_model_name} (Macro F1 = {best_macro_f1:.2f}%) -> Đã cập nhật saved_models/best_model.joblib")
    print(f"[*] Đánh giá xác suất   : {proba_model_name} | Macro ROC-AUC = {macro_roc_auc:.4f} | Macro PR-AUC (AP) = {macro_ap:.4f}")
    print(f"[*] Tổng thời gian chạy : {elapsed_total:.1f} giây")
    print("=" * 84)


if __name__ == "__main__":
    run_tuning_pipeline()
