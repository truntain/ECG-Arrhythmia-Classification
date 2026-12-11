# Phân tích tín hiệu điện tâm đồ (ECG) và xây dựng mô hình học máy tự động phân loại các dạng rối loạn nhịp tim

**Môn học:** Nhập môn Học máy — Trường Công nghệ Thông tin và Truyền thông, Đại học Bách Khoa Hà Nội  
**Nhóm thực hiện:** Group 27  

> **Tài liệu & Liên kết nhanh:**
> - **Tài liệu kỹ thuật & Sơ đồ kiến trúc End-to-End:** [overview.md](overview.md)
> - **Bảng phân công nhiệm vụ giai đoạn cuối kỳ:** [TASK_ASSIGNMENT.md](TASK_ASSIGNMENT.md)
> - **Thư mục kết quả thực nghiệm (`.csv` & biểu đồ 300 DPI):** [results/](results/)
> - **Tải nhanh bộ dữ liệu đã xử lý (`.npz`) & mô hình (`.joblib`):** [GitHub Releases (`v1.0-data`)](https://github.com/truntain/ECG-Arrhythmia-Classification/releases)

---

## 1. Tổng quan đề tài

Đề tài xây dựng hệ thống học máy hoàn chỉnh (*End-to-End*) tự động phân tích tín hiệu điện tâm đồ (ECG) và phân loại **5 nhóm rối loạn nhịp tim theo chuẩn quốc tế ANSI/AAMI EC57** (`N, S, V, F, Q`) dựa trên bộ dữ liệu chuẩn vàng **MIT-BIH Arrhythmia Database** ([PhysioNet](https://physionet.org/content/mitdb/1.0.0/), DOI: `10.13026/C2F305`):

1. **Tiền xử lý tín hiệu (`src/preprocessing/`):** Lọc bỏ 4 bản ghi máy tạo nhịp (`102, 104, 107, 217`), chuẩn hóa kênh chuyển đạo `MLII` trên **44 bản ghi chuẩn** (`360 Hz`), khử nhiễu bằng bộ lọc thông dải **Bandpass Butterworth bậc 4 (`0.5–45 Hz`)** hai chiều không lệch pha (`scipy.signal.filtfilt`), và cắt cửa sổ `[-90, +160]` mẫu quanh đỉnh R (`250 mẫu/nhịp`) thu được **100.694 nhịp tim sạch**.
2. **Trích xuất đặc trưng, PCA & Xử lý mất cân bằng (`src/features/`):** Trích xuất **59 đặc trưng đa miền** (5 đặc trưng khoảng R-R, 12 đặc trưng hình thái phức bộ QRS/T và 42 đặc trưng biến đổi Wavelet rời rạc DWT họ `db4` mức 4). Chia **Stratified Train/Test (80/20)** trước khi biến đổi để chống *Data Leakage*, chuẩn hóa `StandardScaler`, giảm chiều **PCA từ `59 → 26` chiều** (bảo toàn **`98.06%`** phương sai), và cân bằng tập Train bằng **Hybrid Sampling** (`RandomUnderSampler` + `SMOTE`) tạo tập Train cân bằng **63.000 mẫu** (tập Test giữ nguyên **20.139 mẫu** thực tế).
3. **Huấn luyện, Tinh chỉnh Siêu tham số & Đánh giá (`src/models/`):** Huấn luyện và tinh chỉnh bằng **Stratified 5-Fold Cross-Validation** (`GridSearchCV` / `RandomizedSearchCV`) cho 4 mô hình **k-NN, SVM (RBF), Random Forest và XGBoost**, đánh giá toàn diện qua *Accuracy, Macro F1-Score, F1 từng lớp, Confusion Matrix, Multi-class ROC-AUC, PR-AUC* và *Thời gian thực thi*.
4. **Ứng dụng Trực quan hóa & Cảnh báo (`app/main.py`):** Giao diện Web **Streamlit + Plotly** trực quan hóa sóng ECG tương tác, đánh dấu nhãn phân loại trên từng đỉnh R và phát cảnh báo đỏ khi phát hiện nhịp nguy hiểm (`V, S`).

---

## 2. Kết quả thực nghiệm chính (Trên 20.139 nhịp Test thực tế)

Chi tiết toàn bộ bảng số liệu xem tại [results/model_comparison.csv](results/model_comparison.csv), [results/tuning_comparison.csv](results/tuning_comparison.csv) và [results/tuned_per_class_f1.csv](results/tuned_per_class_f1.csv).

### Bảng so sánh 4 mô hình (Baseline vs. Tuned 5-Fold Stratified CV)

| Mô hình (Model) | Siêu tham số tối ưu (5-Fold CV) | Base Acc | **Tuned Acc** | Base Macro F1 | **Tuned Macro F1** | **TB 4 lớp chính (N, S, V, F)** | Train (s) | Infer (ms / 1k nhịp) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **k-NN** | `k=3, metric='euclidean', weights='distance'` | 98.30% | **98.43%** | 75.28% | **76.30%** (+1.02%) | 89.50% | **0.01 s** | 109.85 ms |
| **SVM (RBF)** | `C=50.0, gamma='scale', kernel='rbf'` | 98.88% | **99.05%** | 81.48% | 81.03% | **92.95%** | 14.34 s | 1,248.87 ms |
| **Random Forest** | `n=200, max_depth=32, max_features=0.4` | 98.59% | **98.61%** | 86.01% | 80.68% | 90.85% | 57.24 s | **6.99 ms** |
| **XGBoost (Best)** | `n=550, lr=0.15, depth=6, reg_lambda=3.0` | 98.88% | **98.92%** | 85.81% | **85.93%** (+0.12%) | 92.42% | 22.30 s | **11.51 ms** |

* **Mô hình được chọn triển khai (`saved_models/best_model.joblib`):** **XGBoost (Tuned)** đạt **Macro F1 tổng thể 5 lớp cao nhất (`85.93%`)**, **Accuracy `98.92%`**, bắt đúng `100%` lớp `Q` (`3/3`), **Macro ROC-AUC = `0.9986`**, **Macro PR-AUC = `0.9173`** và tốc độ suy luận siêu nhanh (**`11.51 ms / 1.000 nhịp`**).

| Đường cong Multi-class ROC-AUC & PR-AUC (`XGBoost Tuned`) | Ma trận nhầm lẫn 4 mô hình sau Tuning |
| :---: | :---: |
| ![ROC and PR Curves](results/fig11_roc_pr_curves.png) | ![Tuned Confusion Matrices](results/fig12_tuned_cm.png) |

---

## 3. Danh sách thành viên & Phân công công việc (5 thành viên)

| STT | Họ và tên | MSSV | Nhánh Git | Thư mục / Sản phẩm chính | Nhiệm vụ chính |
| :-: | :--- | :---: | :---: | :--- | :--- |
| 1 | **Trương Thế Thành** | 20235835 | `Thanh` | `data/`, `src/preprocessing/`, `Group27_Baocao.pdf` | Hạ tầng Repo, tải MIT-BIH (`wfdb`), EDA, lọc nhiễu Bandpass Butterworth (`filtfilt`), cắt nhịp AAMI 250 mẫu và tổng hợp Báo cáo cuối kỳ. |
| 2 | **Nguyễn Sỹ Vinh** | 20235875 | `Vinh` | `src/features/`, `src/models/ablation_study.py` | Trích xuất 59 đặc trưng (R-R, QRS/T, Wavelet `db4`), giảm chiều `PCA`, cân bằng `Hybrid SMOTE`, chạy Ablation Study (PCA & Imbalance) và Feature Importance. |
| 3 | **Nguyễn Phạm Anh Tuấn** | 20235863 | `Tuan` | `src/models/` (`k-NN`, `SVM`), `Group27_Slide.pdf` | Huấn luyện & tinh chỉnh siêu tham số 5-Fold CV cho `k-NN` và `SVM (RBF)`, thiết kế trọn bộ Slide bảo vệ (tối đa 15 slide) và kịch bản thuyết trình 10 phút. |
| 4 | **Lê Minh Trọng** | 20239675 | `Trong` | `src/models/` (`RF`, `XGBoost`), `saved_models/best_model.joblib` | Huấn luyện & tinh chỉnh siêu tham số 5-Fold CV cho `Random Forest` và `XGBoost`, đánh giá đa lớp (`ROC-AUC`, `PR-AUC`, `Confusion Matrix`) và hỗ trợ viết Báo cáo cuối kỳ. |
| 5 | **Đào Trọng Công** | 20235665 | `Cong` | `app/main.py`, `README.md` | Xây dựng giao diện trực quan hóa sóng ECG tương tác bằng `Streamlit` + `Plotly`, tích hợp `best_model.joblib` phân loại & cảnh báo nhịp bất thường (`V, S`) và hoàn thiện `README.md`. |

---

## 4. Cấu trúc thư mục dự án (Repository Structure)

```text
ECG-Arrhythmia-Classification/
├── app/
│   └── main.py                              # Giao diện Streamlit Web UI & Cảnh báo bất thường
├── data/
│   ├── download_mitbih.py                   # Script tự động tải 44/48 bản ghi MIT-BIH từ PhysioNet
│   ├── raw/                                 # File gốc (.dat, .hea, .atr) - bị bỏ qua bởi .gitignore
│   └── processed/                           # processed_beats.npz & train_test_features.npz (tải từ Releases)
├── results/                                 # Toàn bộ bảng kết quả (.csv) & 10+ biểu đồ thực nghiệm (.png)
├── saved_models/                            # feature_pipeline.joblib & best_model.joblib (tải từ Releases)
├── src/
│   ├── config.py                            # Hằng số chung (360Hz, cửa sổ [-90,+160], ánh xạ 5 lớp AAMI)
│   ├── preprocessing/
│   │   ├── denoising.py                     # Bộ lọc thông dải Bandpass Butterworth bậc 4 (filtfilt)
│   │   ├── segmentation.py                  # Chọn kênh MLII, ánh xạ AAMI, cắt nhịp 250 mẫu & tính RR
│   │   ├── eda.py                           # Thống kê phân bố nhãn & vẽ biểu đồ fig1..fig4
│   │   └── run_pipeline.py                  # Pipeline chạy trọn gói Module 1 -> processed_beats.npz
│   ├── features/
│   │   ├── extraction.py                    # Trích xuất 59 đặc trưng (5 RR + 12 QRS/T + 42 Wavelet db4)
│   │   ├── dimensionality_imbalance.py      # Chia 80/20, StandardScaler, PCA 26d, Hybrid SMOTE, fig5..fig6
│   │   └── run_features.py                  # Pipeline chạy trọn gói Module 2 -> train_test_features.npz
│   └── models/
│       ├── train_baseline.py                # Huấn luyện & đánh giá 4 mô hình Baseline -> fig7..fig8
│       ├── ablation_study.py                # Nghiên cứu đối chứng PCA, Imbalance & Feature Importance -> fig9..fig10
│       └── tune_and_evaluate.py             # 5-Fold CV Tuning, ROC-AUC/PR-AUC -> fig11..fig12, best_model.joblib
├── overview.md                              # Tài liệu kỹ thuật chi tiết & sơ đồ kiến trúc Mermaid
├── TASK_ASSIGNMENT.md                       # Checklist phân công chi tiết cho 5 thành viên
├── requirements.txt                         # Danh sách thư viện Python chuẩn
├── .gitignore                               # Bỏ qua file dữ liệu nặng (.dat, .npz, .joblib) & môi trường ảo
└── README.md                                # Tài liệu trang chủ & hướng dẫn tái lập thực nghiệm
```

---

## 5. Hướng dẫn cài đặt môi trường & Chạy lại thực nghiệm

### Bước 1: Clone repository và cài đặt thư viện (Python 3.10+)
```bash
git clone https://github.com/truntain/ECG-Arrhythmia-Classification.git
cd ECG-Arrhythmia-Classification
```

* **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```
* **macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt
  ```

### Bước 2: Lấy dữ liệu & Chạy Pipeline (Chọn 1 trong 2 cách)

* **Cách 1 (Nhanh nhất – Tải sẵn từ GitHub Releases `v1.0-data`):**
  1. Truy cập mục [Releases](https://github.com/truntain/ECG-Arrhythmia-Classification/releases) trên GitHub.
  2. Tải `processed_beats.npz` và `train_test_features.npz` đặt vào `data/processed/`.
  3. Tải `feature_pipeline.joblib` và `best_model.joblib` đặt vào `saved_models/`.
  4. Chạy thẳng giao diện Web hoặc các script mô hình ở Bước 3.

* **Cách 2 (Tái lập 100% từ đầu trực tiếp từ PhysioNet):**
  ```bash
  # 1. Tải 44 bản ghi chuẩn AAMI, khử nhiễu Bandpass & cắt 100.694 nhịp tim
  python src/preprocessing/run_pipeline.py

  # 2. Trích xuất 59 đặc trưng (RR, QRS, Wavelet db4), PCA (26d) & Hybrid SMOTE
  python src/features/run_features.py

  # 3. Chạy 4 mô hình Baseline (k-NN, SVM, Random Forest, XGBoost)
  python src/models/train_baseline.py

  # 4. Chạy 5-Fold Stratified CV Hyperparameter Tuning & vẽ ROC-AUC / PR-AUC
  python src/models/tune_and_evaluate.py

  # 5. Chạy Nghiên cứu đối chứng (PCA vs. No-PCA, Imbalance) & Feature Importance
  python src/models/ablation_study.py
  ```

### Bước 3: Khởi chạy giao diện trực quan hóa & cảnh báo Streamlit
```bash
# Tải nhanh 2 bản ghi mẫu (nếu chưa có data/raw/)
python data/download_mitbih.py --records 100 200
streamlit run app/main.py
```

Mở `http://localhost:8501` để kiểm tra giao diện xem sóng ECG tương tác (Plotly zoom/pan, chọn bản ghi `100` hoặc `200`, thay đổi cửa sổ thời gian và đối chiếu bảng nhãn `.atr`).

---

## 6. Quy ước giao tiếp dữ liệu giữa các module (Data Contract)

1. **`data/processed/processed_beats.npz`** (Output Module 1 $\rightarrow$ Input Module 2):
   * `X_beats`: `(100694, 250)` `float32` — Tín hiệu nhịp tim sạch đã lọc Bandpass `0.5–45 Hz` (`[-90, +160]` quanh đỉnh R).
   * `r_peaks`, `pre_rr_samples`, `post_rr_samples`: `(100694,)` `int32` — Tọa độ đỉnh R và khoảng cách mẫu tới nhịp liền trước/sau.
   * `y_labels` (`int64`: `0=N, 1=S, 2=V, 3=F, 4=Q`), `y_symbols` (`<U1`), `record_ids` (`<U3`).
2. **`data/processed/train_test_features.npz` & `saved_models/feature_pipeline.joblib`** (Output Module 2 $\rightarrow$ Input Module 3, 4 & 5):
   * `X_train` `(63000, 26)`, `y_train` `(63000,)` — Tập Train đã qua `StandardScaler`, `PCA (98.06%)` và `Hybrid SMOTE`.
   * `X_test` `(20139, 26)`, `y_test` `(20139,)` — Tập Test giữ nguyên phân bố thực tế.
   * Mảng bổ sung cho Ablation Study: `X_train_pca_unbalanced`, `y_train_unbalanced`, `X_train_scaled_no_pca`, `X_test_scaled_no_pca`, `feature_names` (59 đặc trưng gốc).
   * `saved_models/feature_pipeline.joblib`: Dictionary chứa `scaler`, `pca`, `feature_names`, `wavelet`, `wavelet_level`.
3. **`saved_models/best_model.joblib` & `results/`** (Output Module 3 & 4 $\rightarrow$ Input Module 5 & Báo cáo):
   * `best_model.joblib`: Dictionary chứa `model_name`, `model` (`XGBoost Tuned`), `macro_f1`, `best_params`.
   * `results/`: Chứa toàn bộ file `.csv` và biểu đồ 300 DPI (`fig1..fig12`) dùng trực tiếp cho Báo cáo & Slide.
