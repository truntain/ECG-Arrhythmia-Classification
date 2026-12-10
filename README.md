# Phân tích tín hiệu điện tâm đồ (ECG) và xây dựng mô hình học máy tự động phân loại các dạng rối loạn nhịp tim

**Môn học:** Nhập môn Học máy — Trường CNTT&TT, Đại học Bách Khoa Hà Nội  
**Nhóm thực hiện:** Group 27  
**Phân công chi tiết giai đoạn cuối kỳ:** Xem tại [TASK_ASSIGNMENT.md](TASK_ASSIGNMENT.md)

## 1. Danh sách thành viên & Phân công công việc (4 thành viên)

| STT | Họ và tên | MSSV | Thư mục / Sản phẩm chính | Nhiệm vụ chính |
| :-: | :--- | :---: | :--- | :--- |
| 1 | **Trương Thế Thành** *(Nhóm trưởng)* | 20235835 | `data/`, `src/preprocessing/`, `src/models/`, `Group27_Baocao.pdf` | Hạ tầng Repo, tải MIT-BIH (`wfdb`), lọc nhiễu Bandpass, cắt nhịp AAMI, Hyperparameter Tuning 4 mô hình, ROC-AUC/PR-AUC và tổng hợp Báo cáo cuối kỳ. |
| 2 | **Nguyễn Sỹ Vinh** | 20235875 | `src/features/`, `src/models/ablation_study.py` | Trích xuất 59 đặc trưng (R-R, QRS/T, Wavelet `db4`), giảm chiều `PCA`, cân bằng `Hybrid SMOTE`, chạy Ablation Study (PCA & Imbalance) và Feature Importance. |
| 3 | **Đào Trọng Công** | 20235665 | `app/main.py`, `README.md` | Xây dựng giao diện trực quan hóa sóng ECG tương tác bằng `Streamlit` + `Plotly`, tích hợp `best_model.joblib` phân loại và phát cảnh báo nhịp bất thường (`V, S`). |
| 4 | **Nguyễn Phạm Anh Tuấn** | 20235863 | `Group27_Slide.pdf` | Thiết kế trọn bộ Slide bảo vệ đồ án (tối đa 15 slide), xây dựng kịch bản thuyết trình 10 phút và hỗ trợ hoàn thiện tài liệu nhóm. |

---

## 2. Cấu trúc thư mục dự án (Repository Structure)

```text
ECG-Arrhythmia-Classification/
├── app/                        # Giao diện Streamlit Web UI & Cảnh báo bất thường
│   └── main.py
├── data/                       # Script tải và lưu dữ liệu MIT-BIH
│   ├── download_mitbih.py      # Script tự động tải bản ghi MIT-BIH từ PhysioNet
│   ├── raw/                    # Chứa file gốc (.dat, .hea, .atr) - đã thêm vào .gitignore
│   └── processed/              # Chứa processed_beats.npz & train_test_features.npz
├── results/                    # Lưu toàn bộ biểu đồ thực nghiệm (.png) & bảng kết quả (.csv)
├── saved_models/               # Lưu feature_pipeline.joblib & trọng số các mô hình (.joblib)
├── src/
│   ├── config.py               # Hằng số chung (360Hz, cửa sổ [-90,+160], 5 lớp AAMI)
│   ├── preprocessing/          # Module 1: EDA, lọc nhiễu Bandpass, cắt nhịp, gán nhãn AAMI
│   ├── features/               # Module 2: 59 đặc trưng (RR, QRS, Wavelet db4), PCA & SMOTE
│   └── models/                 # Module 3 & 4: Baseline, Hyperparameter Tuning & Ablation Study
├── TASK_ASSIGNMENT.md          # Checklist phân công chi tiết cho 4 thành viên
├── overview.md                 # Tài liệu kỹ thuật tổng hợp toàn bộ dự án
├── requirements.txt            # Danh sách thư viện Python chuẩn cho cả nhóm
├── .gitignore                  # Bỏ qua file dữ liệu nặng (.dat, .npz, .joblib) & môi trường ảo
└── README.md                   # Hướng dẫn cài đặt và quy ước làm việc nhóm
```

---

## 3. Hướng dẫn cài đặt môi trường & Chạy lại toàn bộ Pipeline

### Bước 1: Clone repository về máy
```bash
git clone https://github.com/truntain/ECG-Arrhythmia-Classification.git
cd ECG-Arrhythmia-Classification
```

### Bước 2: Tạo và kích hoạt môi trường ảo (Khuyến nghị Python 3.10+)
* **Trên Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
* **Trên macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### Bước 3: Cài đặt các thư viện chuẩn
```bash
pip install -r requirements.txt
```

### Bước 4: Chạy tuần tự các module (hoặc tải nhanh `.npz` & `.joblib` từ Drive nhóm)
```bash
# 1. Tải 44 bản ghi chuẩn AAMI, lọc nhiễu Bandpass & cắt 100.694 nhịp tim
python src/preprocessing/run_pipeline.py

# 2. Trích xuất 59 đặc trưng (RR, QRS, Wavelet db4), PCA (26 chiều) & Hybrid SMOTE
python src/features/run_features.py

# 3. Huấn luyện & đánh giá 4 mô hình Baseline (k-NN, SVM, Random Forest, XGBoost)
python src/models/train_baseline.py

# 4. Khởi chạy giao diện trực quan hóa & cảnh báo Streamlit
streamlit run app/main.py
```

---

## 4. Quy ước giao tiếp dữ liệu giữa các module (Data Contract)

Để các thành viên có thể code song song mà không cần chờ đợi nhau, định dạng file bàn giao được thống nhất như sau:
1. **Output của Tiền xử lý (`src/preprocessing/run_pipeline.py`) $\rightarrow$ `data/processed/processed_beats.npz`:**
   * `X_beats`: `(100694, 250)` (`float32`) — tín hiệu nhịp tim đã lọc nhiễu Bandpass `0.5–45 Hz` quanh đỉnh R (`[-90, +160]`).
   * `r_peaks`, `pre_rr_samples`, `post_rr_samples`: `(100694,)` (`int32`) — tọa độ đỉnh R và khoảng cách tới nhịp liền trước/sau.
   * `y_labels`: `(100694,)` (`int64`) — nhãn số `{0: N, 1: S, 2: V, 3: F, 4: Q}`.
   * `y_symbols`, `record_ids`: nhãn chữ AAMI và mã bản ghi của từng nhịp.
2. **Output của Trích xuất đặc trưng (`src/features/run_features.py`) $\rightarrow$ `data/processed/train_test_features.npz` & `saved_models/feature_pipeline.joblib`:**
   * `X_train` (`63000, 26`), `y_train` (`63000,`) — tập Train đã qua `StandardScaler`, `PCA` (26 chiều) và cân bằng `Hybrid SMOTE`.
   * `X_test` (`20139, 26`), `y_test` (`20139,`) — tập Test giữ nguyên phân bố thực tế.
   * Các mảng bổ sung cho Ablation Study: `X_train_pca_unbalanced`, `y_train_unbalanced`, `X_train_scaled_no_pca`, `X_test_scaled_no_pca`, `feature_names` (59 đặc trưng gốc).
   * `saved_models/feature_pipeline.joblib`: chứa `scaler`, `pca`, `feature_names` dùng cho giao diện Streamlit.
3. **Output của Huấn luyện mô hình (`src/models/`) $\rightarrow$ `saved_models/best_model.joblib` & `results/`:**
   * Lưu mô hình tốt nhất tại `saved_models/best_model.joblib` và toàn bộ bảng `.csv`, biểu đồ `.png` tại `results/`.
