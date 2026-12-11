# BẢNG PHÂN CÔNG NHIỆM VỤ DỰ ÁN (TASK ASSIGNMENT)

**Đề tài:** Phân tích tín hiệu điện tâm đồ (ECG) và xây dựng mô hình học máy tự động phân loại các dạng rối loạn nhịp tim  
**Nhóm thực hiện:** Group 27 (5 thành viên)  
**Repository:** https://github.com/truntain/ECG-Arrhythmia-Classification

---

## 1. Yêu cầu đầu ra bắt buộc của môn học (Final Deliverables)

1. **Báo cáo cuối kỳ:** `Group27_Baocao.pdf` — định dạng PDF, **tối đa 25 trang** (mục tiêu chuẩn: 21–24 trang).
2. **Slide thuyết trình:** `Group27_Slide.pdf` — định dạng PDF, **tối đa 15 slide**, trình bày gọn trong **10 phút**.
3. **Báo cáo bắt buộc phải chứa liên kết đến mã nguồn và kết quả thực nghiệm** (thư mục `results/` đầy đủ bảng `.csv` và 12 biểu đồ thực nghiệm trên GitHub).
4. **Sản phẩm hoàn chỉnh:** Pipeline thực nghiệm đầy đủ (Tiền xử lý $\rightarrow$ Đặc trưng/PCA/SMOTE $\rightarrow$ Tuning 4 mô hình & Ablation Study) + **Giao diện Web Streamlit trực quan hóa sóng ECG & cảnh báo bất thường**.

---

## 2. Hiện trạng dự án nền tảng

Các file nền tảng đã được đóng gói trên GitHub Release (`v1.0-data`) để cả 5 thành viên tái lập kết quả đồng bộ:
* **Dữ liệu đã xử lý (`data/processed/`):**
  * `processed_beats.npz` (`100,694 x 250`): Tín hiệu 44 bản ghi chuẩn AAMI đã lọc nhiễu Bandpass `0.5–45 Hz` và cắt nhịp quanh đỉnh R.
  * `train_test_features.npz`: Đã tách Stratified 80/20 gồm `X_train` (`63,000 x 26` đã PCA + Hybrid SMOTE), `X_test` (`20,139 x 26`), cùng các mảng chưa PCA và chưa SMOTE cho Ablation Study.
* **Mô hình & Pipeline đã lưu (`saved_models/`):**
  * `feature_pipeline.joblib` (chứa `scaler`, `pca`, `feature_names`).
  * `best_model.joblib` (**XGBoost Tuned**: Accuracy `98.92%`, Macro F1 `85.93%`, Macro ROC-AUC `0.9986`).
* **Kết quả thực nghiệm (`results/`):** 12 biểu đồ 300 DPI (`fig1..fig12`) cùng toàn bộ bảng `.csv` (`aami_class_distribution.csv`, `model_comparison.csv`, `per_class_f1.csv`, `tuning_comparison.csv`, `tuned_per_class_f1.csv`, `ablation_pca.csv`, `ablation_imbalance.csv`, `feature_importance_top15.csv`).

---

## 3. Tổng quan phân công 5 thành viên (Chia đều 20% / thành viên)

| STT | Họ và tên | MSSV | Nhánh Git | Mảng phụ trách chính | Tỷ lệ đóng góp |
| :-: | :--- | :---: | :---: | :--- | :---: |
| **1** | **Trương Thế Thành** | 20235835 | `Thanh` | Hạ tầng GitHub, Tiền xử lý tín hiệu & Phân đoạn nhịp (Module 1) + Tổng hợp **Báo cáo cuối kỳ (`Group27_Baocao.pdf`)** | 20% |
| **2** | **Nguyễn Sỹ Vinh** | 20235875 | `Vinh` | Trích xuất 59 đặc trưng, PCA, Hybrid SMOTE (Module 2) + **Ablation Study** (PCA & Imbalance) & **Feature Importance** | 20% |
| **3** | **Nguyễn Phạm Anh Tuấn** | 20235863 | `Tuan` | Huấn luyện & Tinh chỉnh 5-Fold CV cho **k-NN & SVM (RBF)** (Module 3) + Thiết kế trọn bộ **Slide bảo vệ (`Group27_Slide.pdf`)** | 20% |
| **4** | **Lê Minh Trọng** | 20239675 | `Trong` | Huấn luyện & Tinh chỉnh 5-Fold CV cho **Random Forest & XGBoost** (Module 4), Đánh giá **ROC-AUC / PR-AUC** & Hỗ trợ Báo cáo | 20% |
| **5** | **Đào Trọng Công** | 20235665 | `Cong` | Xây dựng hoàn chỉnh **Giao diện Web Streamlit & Cảnh báo bất thường** (`app/main.py`) + Hoàn thiện `README.md` | 20% |

---

## 4. Checklist nhiệm vụ chi tiết cho từng thành viên

### 1. Trương Thế Thành (MSSV: 20235835) — Nhánh `Thanh`
* **Nhiệm vụ:**
  - [x] Khởi tạo hạ tầng Repository, `src/config.py`, `requirements.txt`, `.gitignore` và bộ dữ liệu Release `v1.0-data`.
  - [x] Xây dựng pipeline tải dữ liệu MIT-BIH (`data/download_mitbih.py`), EDA chọn kênh `MLII`, khử nhiễu Bandpass Butterworth bậc 4 (`0.5–45 Hz`, `filtfilt`), cắt nhịp `[-90, +160]` (`src/preprocessing/`) xuất `processed_beats.npz` và `fig1..fig4`.
  - [x] Review, merge nhánh các thành viên vào `main` và biên soạn Báo cáo cuối kỳ `Báo cáo final.tex` $\rightarrow$ `Group27_Baocao.pdf` ($\le 25$ trang).

### 2. Nguyễn Sỹ Vinh (MSSV: 20235875) — Nhánh `Vinh`
* **Nhiệm vụ:**
  - [x] Xây dựng pipeline trích xuất 59 đặc trưng đa miền (5 R-R + 12 Hình thái QRS/T + 42 Wavelet `db4`), chia 80/20 chống Data Leakage, `StandardScaler` + `PCA` (`59 -> 26` chiều, `98.06%`) và `Hybrid SMOTE` (`63,000` mẫu Train) xuất `train_test_features.npz`, `feature_pipeline.joblib`, `fig5..fig6`.
  - [x] Triển khai `src/models/ablation_study.py`: Thí nghiệm đối chứng `PCA vs. No-PCA` (`ablation_pca.csv`), 4 phương pháp xử lý mất cân bằng (`ablation_imbalance.csv`, `fig9_ablation_comparison.png`), và Top 15 `Feature Importance` (`feature_importance_top15.csv`, `fig10_feature_importance.png`).
  - [x] Viết báo cáo phân tích ngắn (`results/ablation_notes.md`) phục vụ Chương 5 Báo cáo cuối kỳ.

### 3. Nguyễn Phạm Anh Tuấn (MSSV: 20235863) — Nhánh `Tuan`
* **Nhiệm vụ:**
  - [x] Tham gia huấn luyện Baseline và tinh chỉnh siêu tham số 5-Fold Stratified CV (`GridSearchCV`) tối ưu `f1_macro` cho 2 mô hình **k-NN** và **SVM (RBF)** (`src/models/train_baseline.py`, `src/models/tune_and_evaluate.py`).
  - [ ] Thiết kế trọn bộ Slide bảo vệ **`Group27_Slide.pdf`** (định dạng PDF, **tối đa 15 slide**, trình bày gọn trong **10 phút**, ưu tiên sơ đồ, bảng số liệu và biểu đồ từ `results/`).
  - [ ] Soạn kịch bản phân bổ thời gian thuyết trình 10 phút (~40 giây/slide) cho 5 thành viên.

### 4. Lê Minh Trọng (MSSV: 20239675) — Nhánh `Trong`
* **Nhiệm vụ:**
  - [x] Tham gia huấn luyện Baseline và tinh chỉnh siêu tham số 5-Fold Stratified CV (`RandomizedSearchCV`) tối ưu `f1_macro` cho 2 mô hình cây **Random Forest** và **XGBoost** (`src/models/train_baseline.py`, `src/models/tune_and_evaluate.py`).
  - [x] Tổng hợp bảng so sánh 4 mô hình (`model_comparison.csv`, `tuning_comparison.csv`, `tuned_per_class_f1.csv`), vẽ đường cong đa lớp **ROC-AUC / PR-AUC** (`fig11_roc_pr_curves.png`), Ma trận nhầm lẫn tối ưu (`fig12_tuned_cm.png`) và đóng gói `saved_models/best_model.joblib`.
  - [x] Phối hợp rà soát nội dung lý thuyết thuật toán, phân tích kết quả thực nghiệm và kiểm lỗi định dạng Báo cáo cuối kỳ.

### 5. Đào Trọng Công (MSSV: 20235665) — Nhánh `Cong`
* **Nhiệm vụ:**
  - [x] Giai đoạn 1: Xây dựng giao diện Streamlit + Plotly xem sóng ECG tương tác, chọn bản ghi MIT-BIH và đối chiếu nhãn bác sĩ `.atr` (`app/main.py`).
  - [ ] Giai đoạn 2: Tích hợp trọn vẹn `denoising.py` $\rightarrow$ `extraction.py` $\rightarrow$ `feature_pipeline.joblib` $\rightarrow$ `best_model.joblib`, hỗ trợ upload `.csv` + tự động dò đỉnh R (`find_peaks`), thống kê BPM và bật **Hộp Cảnh báo Đỏ khẩn cấp** khi phát hiện nhịp `V` hoặc `S`.
  - [ ] Chụp 2 ảnh màn hình giao diện (`results/ui_normal_demo.png`, `results/ui_alert_demo.png`) để chèn vào Chương 6 Báo cáo cuối kỳ và cập nhật `README.md`.

---

## 5. Quy trình làm việc trên GitHub (Cho cả 5 thành viên)

> **Lưu ý:** Không push trực tiếp lên nhánh `main`. Các thành viên làm việc trên nhánh cá nhân (`Thanh`, `Vinh`, `Tuan`, `Trong`, `Cong`) rồi tạo Pull Request để review và merge về `main`.

```powershell
# 1. Cập nhật code mới nhất từ nhánh main
git checkout main
git pull origin main

# 2. Chuyển sang nhánh cá nhân
git checkout -b <TenNhanh>   # Nếu nhánh chưa tồn tại trên máy
# hoặc: git checkout <TenNhanh>

# 3. Đẩy code và kết quả (results/) lên GitHub
git add .
git commit -m "feat(<module>): mo ta ngan gon nhung gi da lam"
git push -u origin <TenNhanh>
```
