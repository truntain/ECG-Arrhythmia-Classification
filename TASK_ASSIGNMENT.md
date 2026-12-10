# BẢNG PHÂN CÔNG NHIỆM VỤ GIAI ĐOẠN CUỐI KỲ (TASK ASSIGNMENT)

**Đề tài:** Phân tích tín hiệu điện tâm đồ (ECG) và xây dựng mô hình học máy tự động phân loại các dạng rối loạn nhịp tim  
**Nhóm thực hiện:** Group 27 (4 thành viên chính thức)  
**Repository:** https://github.com/truntain/ECG-Arrhythmia-Classification

---

## 1. Yêu cầu đầu ra bắt buộc của môn học (Final Deliverables)

1. **Báo cáo cuối kỳ:** `Group27_Baocao.pdf` — định dạng PDF, **tối đa 25 trang** (mục tiêu chuẩn: 20–23 trang).
2. **Slide thuyết trình:** `Group27_Slide.pdf` — định dạng PDF, **tối đa 15 slide**, trình bày gọn trong **10 phút**.
3. **Báo cáo bắt buộc phải chứa liên kết đến mã nguồn và kết quả thực nghiệm** (thư mục `results/` đầy đủ bảng `.csv` và biểu đồ thực nghiệm trên GitHub).
4. **Sản phẩm hoàn chỉnh:** Pipeline thực nghiệm đầy đủ (Tiền xử lý $\rightarrow$ Đặc trưng/PCA/SMOTE $\rightarrow$ Tuning 4 mô hình & Ablation Study) + **Giao diện Web Streamlit trực quan hóa sóng ECG & cảnh báo bất thường**.

---

## 2. Hiện trạng dự án đã có sẵn (Nền tảng để cả 4 người làm song song)

Các file nền tảng đã được chạy xong và sẵn sàng để tất cả thành viên sử dụng ngay mà không phải chờ đợi nhau:
* **Dữ liệu đã xử lý (trên Google Drive nhóm / `data/processed/`):**
  * `processed_beats.npz` (`100,694 x 250`): Tín hiệu 44 bản ghi chuẩn AAMI đã lọc nhiễu Bandpass `0.5–45 Hz` và cắt nhịp quanh đỉnh R.
  * `train_test_features.npz`: Đã tách Stratified 80/20 gồm `X_train` (`63,000 x 26` đã PCA + Hybrid SMOTE), `X_test` (`20,139 x 26`), đồng thời có sẵn `X_train_pca_unbalanced`, `y_train_unbalanced`, `X_train_scaled_no_pca`, `X_test_scaled_no_pca` và `feature_names` (59 đặc trưng gốc).
* **Mô hình Baseline & Pipeline đã lưu (`saved_models/`):**
  * `feature_pipeline.joblib` (chứa `scaler`, `pca`, `feature_names`).
  * `best_model.joblib` (và 4 mô hình Baseline riêng lẻ: `knn_model.joblib`, `svm_rbf_model.joblib`, `random_forest_model.joblib`, `xgboost_model.joblib`).
* **Tài liệu & Kết quả nền trên GitHub:** `overview.md`, `Báo cáo lần 1.tex`, và 8 biểu đồ `results/fig1..fig8.png` + `model_comparison.csv`, `per_class_f1.csv`.

---

## 3. Tổng quan phân công 4 thành viên

| STT | Họ và tên | MSSV | Nhánh Git | Mảng phụ trách chính (Giai đoạn Cuối kỳ) |
| :-: | :--- | :---: | :---: | :--- |
| **1** | **Nguyễn Sỹ Vinh** | 20235875 | `Vinh` | Nghiên cứu đối chứng (**Ablation Study**: PCA & Imbalance) + **Feature Importance** |
| **2** | **Trương Thế Thành** *(Nhóm trưởng)* | 20235835 | `Thanh` | **Hyperparameter Tuning** 4 mô hình (5-Fold CV), **ROC-AUC / PR-AUC** & **Tổng hợp Báo cáo cuối kỳ (`Group27_Baocao.pdf`)** |
| **3** | **Đào Trọng Công** | 20235665 | `Cong` | Xây dựng hoàn chỉnh **Giao diện Web Streamlit & Cảnh báo bất thường** (`app/main.py`) + Cập nhật `README.md` |
| **4** | **Nguyễn Phạm Anh Tuấn** | 20235863 | `Tuan` | Thiết kế trọn bộ **Slide bảo vệ (`Group27_Slide.pdf` – tối đa 15 slide / 10 phút)** + Kịch bản thuyết trình |

---

## 4. Checklist nhiệm vụ chi tiết cho từng thành viên

### 👤 1. Nguyễn Sỹ Vinh (MSSV: 20235875) — Nhánh `Vinh`
* **Đầu vào:** `data/processed/train_test_features.npz` (dùng trực tiếp các mảng `X_train_scaled_no_pca`, `X_train_pca_unbalanced`, `X_train`, `X_test`, `feature_names`).
* **Nhiệm vụ cần hoàn thành:**
  - [ ] Tạo script `src/models/ablation_study.py`.
  - [ ] **Thí nghiệm 1 (PCA vs. No-PCA):** Chạy 4 mô hình (`k-NN`, `SVM`, `Random Forest`, `XGBoost`) trên tập 59 đặc trưng gốc (`No-PCA`) so sánh với tập 26 chiều (`PCA`) về `Accuracy`, `Macro F1` và `Train/Inference Time`. Xuất bảng `results/ablation_pca.csv`.
  - [ ] **Thí nghiệm 2 (So sánh kỹ thuật xử lý mất cân bằng):** Chạy mô hình mạnh nhất (XGBoost / Random Forest) trên 4 kịch bản: *(1) Không cân bằng*, *(2) `class_weight='balanced'`*, *(3) SMOTE thuần*, *(4) Hybrid SMOTE + RandomUnderSampler*. Xuất bảng `results/ablation_imbalance.csv` và vẽ biểu đồ `results/fig9_ablation_comparison.png`.
  - [ ] **Thí nghiệm 3 (Feature Importance):** Huấn luyện Random Forest / XGBoost trên 59 đặc trưng gốc (`feature_names`), vẽ biểu đồ **Top 15 đặc trưng quan trọng nhất** lưu tại `results/fig10_feature_importance.png`.
  - [ ] Viết file ghi chú nhận xét ngắn (~1 trang) giải thích ý nghĩa của 3 bảng/biểu đồ trên và gửi lên nhóm chung để đưa vào Báo cáo & Slide.

---

### 👤 2. Trương Thế Thành (MSSV: 20235835 — Nhóm trưởng) — Nhánh `Thanh`
* **Đầu vào:** `data/processed/train_test_features.npz`, `src/models/train_baseline.py` và kết quả thực nghiệm của các thành viên.
* **Nhiệm vụ cần hoàn thành:**
  - [ ] Tạo script `src/models/tune_and_evaluate.py` chạy **Hyperparameter Tuning** với `StratifiedKFold (k=5)` (`GridSearchCV` / `RandomizedSearchCV`) tối ưu theo `f1_macro` cho cả 4 mô hình (`k-NN`, `SVM`, `Random Forest`, `XGBoost`).
  - [ ] Xuất bảng so sánh `Baseline vs. Tuned` tại `results/tuning_comparison.csv`, cập nhật mô hình tốt nhất vào `saved_models/best_model.joblib`.
  - [ ] Vẽ đường cong đánh giá đa lớp **Multi-class ROC-AUC & Precision-Recall Curve (PR-AUC)** lưu tại `results/fig11_roc_pr_curves.png` và Confusion Matrix tối ưu tại `results/fig12_tuned_cm.png`.
  - [ ] Review code, merge các nhánh (`Vinh`, `Cong`, `Tuan`) vào `main` và kiểm tra tính đầy đủ của mã nguồn + thư mục `results/` trên GitHub.
  - [ ] Biên soạn và xuất bản **Báo cáo cuối kỳ `Group27_Baocao.pdf`** (từ `Báo cáo final.tex`, chuẩn 20–23 trang, tối đa 25 trang, có link mã nguồn & kết quả thực nghiệm).

---

### 👤 3. Đào Trọng Công (MSSV: 20235665) — Nhánh `Cong`
* **Đầu vào (có sẵn để làm ngay):** `src/preprocessing/denoising.py`, `src/features/extraction.py`, `saved_models/feature_pipeline.joblib`, `saved_models/best_model.joblib` và dữ liệu mẫu trong `data/raw/`.
* **Nhiệm vụ cần hoàn thành:**
  - [ ] Hoàn thiện giao diện Web **Streamlit** tại `app/main.py` với đầy đủ các chức năng:
    - [ ] **Chế độ 1:** Chọn trực tiếp bản ghi MIT-BIH (chọn khoảng thời gian bất kỳ, ví dụ `0s – 15s`), hiển thị sóng và đối chiếu **Dự đoán của AI vs. Nhãn thật bác sĩ (`.atr`)**.
    - [ ] **Chế độ 2:** Upload file `.csv` tín hiệu ECG mới, tự động lọc nhiễu Bandpass (`0.5–45 Hz`) và tự động dò đỉnh R (`scipy.signal.find_peaks`) khi không có file `.atr`.
    - [ ] Vẽ đồ thị sóng ECG tương tác bằng **Plotly** (zoom/pan, bật/tắt sóng thô vs. sóng sạch), đánh dấu chấm màu trên từng đỉnh R theo nhãn (`N`: xanh lá, `S`: cam, `V`: đỏ, `F`: tím, `Q`: xám) kèm độ tự tin `%`.
    - [ ] Hiển thị Dashboard thống kê: Nhịp tim trung bình (**BPM**), biểu đồ tỷ lệ `%` 5 lớp, bảng chi tiết các nhịp bất thường theo giây.
    - [ ] **Hệ thống Cảnh báo Y tế:** Bật **Hộp Cảnh báo Đỏ khẩn cấp** khi phát hiện nhịp ngoại tâm thu thất (`V`) hoặc tỷ lệ nhịp trên thất (`S`) vượt ngưỡng an toàn.
  - [ ] Chụp 2–3 ảnh màn hình giao diện sắc nét (`results/ui_normal_demo.png`, `results/ui_alert_demo.png`), viết 0.5 trang mô tả luồng hoạt động giao diện gửi lên nhóm chung.
  - [ ] Cập nhật hoàn chỉnh `README.md` trên trang chủ GitHub (bảng kết quả cuối cùng, ảnh demo giao diện, hướng dẫn chạy ứng dụng).

---

### 👤 4. Nguyễn Phạm Anh Tuấn (MSSV: 20235863) — Nhánh `Tuan`
* **Đầu vào (có sẵn để làm ngay):** `overview.md`, `Báo cáo lần 1.tex`, và 8 biểu đồ nền `results/fig1..fig8.png` (có thể dựng trước 11–12 slide đầu ngay từ hôm nay, sau đó lắp thêm ảnh mới từ nhóm).
* **Nhiệm vụ cần hoàn thành:**
  - [ ] Thiết kế trọn bộ Slide bảo vệ **`Group27_Slide.pdf`** (định dạng PDF, **tối đa 15 slide**, trình bày trong **10 phút**, ưu tiên sơ đồ, bảng số liệu và hình ảnh, hạn chế chữ dài).
  - [ ] Đảm bảo bố cục đầy đủ các nội dung cốt lõi (gợi ý 15 slide):
    1. Trang bìa (Tên đề tài, 4 thành viên Nhóm 27, Link GitHub).
    2. Đặt vấn đề, Mục tiêu & 5 nhóm rối loạn nhịp chuẩn AAMI (`N, S, V, F, Q`).
    3. Bộ dữ liệu MIT-BIH (44 bản ghi, 100.694 nhịp) & Thách thức kỹ thuật.
    4. Kiến trúc tổng thể hệ thống End-to-End (Sơ đồ khối 5 giai đoạn).
    5. Tiền xử lý tín hiệu: Lọc nhiễu Bandpass `0.5–45 Hz` & Cắt nhịp 250 mẫu (`fig2`, `fig3`).
    6. Trích xuất 59 đặc trưng đa miền (R-R, Hình thái QRS/T, Wavelet `db4`).
    7. Giảm chiều PCA (`59 → 26`, giữ `98.06%`) & Cân bằng Hybrid SMOTE (`fig5`, `fig6`).
    8. Thiết lập thực nghiệm 4 mô hình (`k-NN`, `SVM`, `Random Forest`, `XGBoost`) & Metrics.
    9. Kết quả thực nghiệm & Tuning siêu tham số (Bảng so sánh Accuracy, Macro F1, Tốc độ).
    10. Phân tích Ma trận nhầm lẫn (`fig7` / `fig12`) & Đường cong ROC-AUC / PR-AUC (`fig11`).
    11. Nghiên cứu đối chứng 1: Hiệu quả PCA & Xử lý mất cân bằng lớp (`fig9`).
    12. Nghiên cứu đối chứng 2: Độ quan trọng đặc trưng (`fig10` – Feature Importance).
    13. Demo Sản phẩm: Giao diện Web Streamlit & Cảnh báo bất thường (`ui_normal_demo`, `ui_alert_demo`).
    14. Kết luận, Hạn chế & Hướng phát triển.
    15. Lời cảm ơn, Link/QR GitHub Mã nguồn & Q&A.
  - [ ] Soạn kèm **Kịch bản phân bổ thời gian thuyết trình 10 phút** (~40 giây/slide) cho 4 thành viên và gửi lên nhóm chung.

---

## 5. Quy trình làm việc trên GitHub (Bắt buộc cho cả 4 thành viên)

> ⚠️ **Lưu ý:** Tuyệt đối **không push trực tiếp lên nhánh `main`**. Mọi thành viên làm việc trên nhánh riêng của mình rồi tạo Pull Request để nhóm trưởng review và merge.

```powershell
# 1. Cập nhật code mới nhất từ nhánh main
git checkout main
git pull origin main

# 2. Chuyển sang nhánh cá nhân (thay <TenNhanh> bằng Vinh, Thanh, Cong, hoặc Tuan)
git checkout -b <TenNhanh>   # Nếu nhánh chưa tồn tại trên máy
# hoặc: git checkout <TenNhanh>

# 3. Sau khi code xong & kiểm tra chạy không lỗi, đẩy code và kết quả (results/) lên GitHub
git add .
git commit -m "feat(<module>): mo ta ngan gon nhung gi da lam"
git push -u origin <TenNhanh>
```
