# ĐẠI HỌC BÁCH KHOA HÀ NỘI
## TRƯỜNG CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG
### TÀI LIỆU KỸ THUẬT TỔNG HỢP DỰ ÁN (PROJECT OVERVIEW & ARCHITECTURE)

* **Môn học:** Nhập môn Học máy
* **Tên đề tài:** Phân tích tín hiệu điện tâm đồ (ECG) và xây dựng mô hình học máy tự động phân loại các dạng rối loạn nhịp tim
* **Nhóm thực hiện:** Group 27 (5 thành viên)
* **Liên kết mã nguồn (GitHub Repository):** [https://github.com/truntain/ECG-Arrhythmia-Classification](https://github.com/truntain/ECG-Arrhythmia-Classification)
* **Dữ liệu đã xử lý & Mô hình (GitHub Release `v1.0-data`):** [https://github.com/truntain/ECG-Arrhythmia-Classification/releases](https://github.com/truntain/ECG-Arrhythmia-Classification/releases)

### Danh sách thành viên & Trạng thái hoàn thiện

| STT | Họ và tên | MSSV | Mảng phụ trách chính | Trạng thái hiện tại |
| :-: | :--- | :---: | :--- | :--- |
| 1 | **Trương Thế Thành** | 20235835 | Hạ tầng GitHub, Tiền xử lý tín hiệu & Phân đoạn nhịp (Module 1) & Tổng hợp Báo cáo cuối kỳ (`Group27_Baocao.pdf`) | **Đã hoàn thành Module 1** (Đang hoàn thiện Báo cáo cuối kỳ) |
| 2 | **Nguyễn Sỹ Vinh** | 20235875 | Trích xuất 59 đặc trưng, PCA, Hybrid SMOTE (Module 2) & Nghiên cứu đối chứng (`Ablation Study`, `Feature Importance`) | **Đã hoàn thành 100%** (Module 2 & Ablation Study) |
| 3 | **Nguyễn Phạm Anh Tuấn** | 20235863 | Huấn luyện & Tinh chỉnh `k-NN`, `SVM (RBF)` (Module 3), Thiết kế trọn bộ Slide (`Group27_Slide.pdf` – tối đa 15 slide) & Kịch bản 10 phút | **Đã xong Code Tuning** (Đang thiết kế bộ 15 slide) |
| 4 | **Lê Minh Trọng** | 20239675 | Huấn luyện & Tinh chỉnh `Random Forest`, `XGBoost` (Module 4), Đánh giá tổng hợp (`ROC-AUC`, `PR-AUC`, `Confusion Matrix`) & Hỗ trợ Báo cáo | **Đã hoàn thành 100%** (Tuning, ROC/PR & `best_model.joblib`) |
| 5 | **Đào Trọng Công** | 20235665 | Giao diện Web Streamlit trực quan hóa sóng ECG, Cảnh báo bất thường (`app/main.py`) & Cập nhật `README.md` | **Đã xong Giai đoạn 1** (Đang tích hợp AI dự đoán & cảnh báo) |

---

## 1. MÔ TẢ BÀI TOÁN (PROBLEM DESCRIPTION)

### 1.1. Bối cảnh và Động lực
Bệnh lý tim mạch và rối loạn nhịp tim (Arrhythmia) là một trong những nguyên nhân gây tử vong hàng đầu trên thế giới. Điện tâm đồ (Electrocardiogram - ECG) là phương pháp chẩn đoán không xâm lấn tiêu chuẩn để ghi lại hoạt động điện học của tim theo thời gian. Tuy nhiên, việc bác sĩ đọc thủ công các bản ghi Holter ECG kéo dài 24 giờ (hơn 100.000 nhịp tim) rất tốn thời gian, dễ xảy ra sai sót do mệt mỏi và khó phát hiện tức thời các nhịp ngoại tâm thu xuất hiện thoáng qua nhưng nguy hiểm. Do đó, xây dựng một hệ thống học máy hoàn chỉnh (End-to-End) tự động phân tích tín hiệu ECG, phân loại 5 nhóm rối loạn nhịp và cảnh báo bất thường có ý nghĩa thực tiễn lớn trong hỗ trợ chẩn đoán lâm sàng.

### 1.2. Phát biểu bài toán dưới góc độ Học máy
* **Đầu vào (Input):** Tín hiệu ECG 1 chiều thu từ điện cực chuyển đạo chính **MLII**, tần số lấy mẫu $f_s = 360\text{ Hz}$. Tại mỗi đỉnh R ($r_k$), tín hiệu sau khử nhiễu được cắt thành cửa sổ nhịp tim độc lập $\mathbf{x}_k \in \mathbb{R}^{250}$ (`[-90, +160]` mẫu quanh đỉnh R $\approx 0.694\text{ giây}$), đi kèm tọa độ thời gian giữa các đỉnh R liên tiếp.
* **Biến đổi đặc trưng:** Từ mỗi nhịp $\mathbf{x}_k$, hệ thống trích xuất vector đặc trưng đa miền $\mathbf{f}_k \in \mathbb{R}^{59}$ (5 đặc trưng khoảng R-R, 12 đặc trưng hình thái QRS/T và 42 đặc trưng biến đổi Wavelet rời rạc DWT họ `db4` mức 4), sau đó chuẩn hóa (`StandardScaler`) và giảm chiều bằng **PCA** xuống không gian $\mathbf{z}_k \in \mathbb{R}^{26}$ (bảo toàn $98.06\%$ phương sai).
* **Đầu ra (Output):** Dự đoán nhãn phân loại $\hat{y}_k \in \{N, S, V, F, Q\}$ (mã hóa thành $\{0, 1, 2, 3, 4\}$) theo tiêu chuẩn quốc tế **ANSI/AAMI EC57**:
  1. **N (Normal / Bundle branch block beats – Nhãn 0):** Nhịp xoang bình thường và các nhịp dẫn truyền nhánh lành tính.
  2. **S (Supraventricular ectopic beats – SVEB – Nhãn 1):** Ngoại tâm thu trên thất (phát sinh từ tâm nhĩ hoặc nút nhĩ thất, thường đập sớm hơn bình thường).
  3. **V (Ventricular ectopic beats – VEB – Nhãn 2):** Ngoại tâm thu thất (nhịp bất thường nguy hiểm phát sinh từ tâm thất, phức bộ QRS giãn rộng, cần cảnh báo đỏ).
  4. **F (Fusion beats – Nhãn 3):** Nhịp hỗn hợp (kết hợp giữa nhịp thất và nhịp bình thường).
  5. **Q (Unknown / Unclassifiable beats – Nhãn 4):** Nhịp không phân loại được hoặc nhịp lai máy tạo nhịp.

### 1.3. Thách thức kỹ thuật cốt lõi
* **Nhiễu tín hiệu y sinh:** Tín hiệu ECG gốc bị biến dạng bởi trôi đường cơ sở (Baseline wander $< 0.5\text{ Hz}$), nhiễu nguồn điện ($50/60\text{ Hz}$) và nhiễu cơ EMG tần số cao.
* **Số chiều đặc trưng lớn và đa cộng tuyến:** Khi ghép nối hệ số Wavelet nhiều mức với đặc trưng hình thái, hiện tượng tương quan mạnh giữa các đặc trưng làm chậm tốc độ hội tụ của `SVM` và giảm hiệu quả khoảng cách của `k-NN`.
* **Mất cân bằng lớp cực đoan (Extreme Class Imbalance):** Trên 44 bản ghi chuẩn AAMI, lớp bình thường `N` chiếm tới **$89.47\%$**, trong khi các lớp bệnh lý quan trọng như `S` ($2.76\%$), `F` ($0.80\%$) và `Q` ($0.01\%$) chiếm tỷ lệ rất nhỏ.

---

## 2. TẬP DỮ LIỆU & KHÁM PHÁ DỮ LIỆU THỰC TẾ (DATASET & EDA)

### 2.1. Thông số bộ dữ liệu MIT-BIH Arrhythmia Database
* **Nguồn công bố:** Viện Công nghệ Massachusetts (MIT) và Bệnh viện Beth Israel trên cổng PhysioNet ([https://physionet.org/content/mitdb/1.0.0/](https://physionet.org/content/mitdb/1.0.0/), DOI: `10.13026/C2F305`).
* **Quy mô gốc:** 48 bản ghi hai kênh từ 47 bệnh nhân (mỗi bản ghi dài 30 phút = `650.000` mẫu, $f_s = 360\text{ Hz}$, độ phân giải ADC 11-bit trên dải $\pm 5\text{ mV}$).
* **Lọc bản ghi chuẩn AAMI EC57:** Loại bỏ 4 bản ghi chứa nhịp máy tạo nhịp chủ đạo (`102, 104, 107, 217`), giữ lại **44 bản ghi tiêu chuẩn** trong `data/raw/`.
* **Chuẩn hóa kênh chuyển đạo `MLII`:** Qua EDA kiểm tra header (`.hea`) của cả 44 bản ghi, phát hiện 43/44 bản ghi đặt `MLII` ở kênh 0, riêng **bản ghi `114`** đặt `V5` ở kênh 0 và `MLII` ở kênh 1. Hàm `select_mlii_channel` đã tự động dò tên kênh `record.sig_name` để lấy đồng nhất chuyển đạo `MLII` cho cả 44 bản ghi.

### 2.2. Bảng thống kê thực tế 5 lớp AAMI EC57 và Phân chia Train/Test (80/20)
*(Trích xuất từ [results/aami_class_distribution.csv](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/results/aami_class_distribution.csv), `processed_beats.npz` và `train_test_features.npz`)*

| Mã số | Nhãn AAMI | Tên nhóm rối loạn nhịp | Ký hiệu gốc (`.atr`) | Tổng đỉnh R | Số nhịp hợp lệ `[-90, +160]` | Tỷ lệ (%) | Tập Train gốc $\rightarrow$ Sau Hybrid SMOTE | Tập Test (20%) |
| :-: | :-: | :--- | :---: | :-: | :-: | :-: | :-: | :-: |
| 0 | **N** | Normal & Bundle Branch Block | `N, L, R, e, j` | 90,125 | **90,088** | 89.47% | 72,070 $\rightarrow$ **25,000** | 18,018 |
| 1 | **S** | Supraventricular Ectopic (SVEB) | `A, a, J, S` | 2,781 | **2,781** | 2.76% | 2,225 $\rightarrow$ **12,000** | 556 |
| 2 | **V** | Ventricular Ectopic (VEB - Nguy hiểm) | `V, E` | 7,009 | **7,008** | 6.96% | 5,606 $\rightarrow$ **15,000** | 1,402 |
| 3 | **F** | Fusion Beat | `F` | 803 | **802** | 0.80% | 642 $\rightarrow$ **8,000** | 160 |
| 4 | **Q** | Unknown / Unclassifiable | `/, f, Q` | 15 | **15** | 0.01% | 12 $\rightarrow$ **3,000** | 3 |
| — | **Tổng** | **5 nhóm chuẩn AAMI** | *Đã bỏ ký hiệu phi nhịp* | **100,733** | **100,694** | **100.00%** | **80,555 $\rightarrow$ 63,000** | **20,139** |

*(Ghi chú: 39 nhịp nằm sát biên đầu $r_k < 90$ hoặc biên cuối $r_k + 160 > 650,000$ được loại bỏ để 100% nhịp cắt ra đều có đúng kích thước 250 mẫu).*

---

## 3. SƠ ĐỒ KIẾN TRÚC & LUỒNG TRIỂN KHAI HỆ THỐNG (SYSTEM ARCHITECTURE)

### 3.1. Sơ đồ 1: Pipeline Huấn luyện & Đánh giá End-to-End (Chống Data Leakage)

```mermaid
flowchart TD
    subgraph S1 ["GIAI ĐOẠN 1: TIỀN XỬ LÝ TÍN HIỆU & PHÂN ĐOẠN NHỊP (src/preprocessing/)"]
        A1[("MIT-BIH Dataset\n48 bản ghi gốc, 360 Hz")] --> A2["Lọc 44 bản ghi chuẩn AAMI\nBỏ 102, 104, 107, 217\nTự động chọn kênh MLII"]
        A2 --> A3["Khử nhiễu Bandpass (denoising.py)\nButterworth bậc 4 (0.5 - 45 Hz)\nLọc 2 chiều Zero-phase (filtfilt)"]
        A3 --> A4["Ánh xạ 5 lớp AAMI & Cắt nhịp (segmentation.py)\nBỏ ký hiệu rác (+, ~, |)\nCắt [-90, +160] quanh đỉnh R = 250 mẫu"]
        A4 --> A5[("processed_beats.npz (84.6 MB)\nX_beats: 100,694 x 250\nr_peaks, pre/post_rr, y_labels")]
    end

    subgraph S2 ["GIAI ĐOẠN 2: TRÍCH XUẤT 59 ĐẶC TRƯNG ĐA MIỀN (src/features/extraction.py)"]
        A5 --> B1["Nhóm 1: Khoảng R-R (5 chiều)\nPre-RR, Post-RR, Local-RR (10 nhịp)\nRatio Pre/Local, Ratio Post/Pre"]
        A5 --> B2["Nhóm 2: Hình thái QRS & T (12 chiều)\nBiên độ R, Q, S, T, P-P, Độ rộng QRS\nDiện tích, Năng lượng, Độ dốc, Skew, Kurt"]
        A5 --> B3["Nhóm 3: Biến đổi Wavelet DWT (42 chiều)\nHọ sóng db4 mức 4 (pywt.wavedec)\n22 hệ số cA4 + 20 thống kê trên 5 băng tần"]
        B1 & B2 & B3 --> B4["Ghép nối Vector đặc trưng tổng hợp\nMa trận: 100,694 x 59 chiều"]
    end

    subgraph S3 ["GIAI ĐOẠN 3: CHIA TRAIN/TEST, PCA & CÂN BẰNG LỚP (Chống Data Leakage)"]
        B4 --> C0{"Chia Stratified Split 80/20\nTRƯỚC KHI FIT SCALER, PCA & SMOTE"}
        C0 -->|"Nhánh Train (80% = 80,555 mẫu)"| C1["Fit StandardScaler + Fit PCA (98.06%)\nNén 59 -> 26 thành phần chính"]
        C1 --> C2["Cân bằng Hybrid Sampling (Chỉ trên Train)\nRandomUnderSampler (N -> 25,000)\n+ SMOTE (V:15k, S:12k, F:8k, Q:3k)"]
        C2 --> C3[("X_train: 63,000 x 26\ntrain_test_features.npz")]
        C1 -.->|"Lưu bộ biến đổi"| P1[("feature_pipeline.joblib\n(Scaler + PCA + feature_names)")]
        C0 -->|"Nhánh Test (20% = 20,139 mẫu)"| C4["Chỉ dùng transform() từ Scaler & PCA\nGiữ nguyên phân bố bệnh viện thực tế"]
        C4 --> C5[("X_test: 20,139 x 26\n(N:18018, S:556, V:1402, F:160, Q:3)")]
    end

    subgraph S4 ["GIAI ĐOẠN 4: HUẤN LUYỆN, 5-FOLD CV TUNING & ĐÁNH GIÁ (src/models/)"]
        C3 --> D0["Tinh chỉnh Siêu tham số (tune_and_evaluate.py)\nStratified 5-Fold CV tối ưu theo Macro F1\n(GridSearchCV / RandomizedSearchCV)"]
        D0 --> D1["k-NN (Tuned)\nk=3, euclidean\nAcc: 98.43% | F1: 76.30%"]
        D0 --> D2["SVM RBF (Tuned)\nC=50, scale\nAcc: 99.05% | F1: 81.03%"]
        D0 --> D3["Random Forest (Tuned)\nn=200, depth=32\nAcc: 98.61% | F1: 80.68%"]
        D0 --> D4["XGBoost (Tuned - BEST)\nn=550, lr=0.15, depth=6\nAcc: 98.92% | F1: 85.93%"]
        D1 & D2 & D3 & D4 --> D5["Đánh giá độc lập trên X_test (20,139 nhịp)\nAccuracy, Macro F1, Confusion Matrix 5x5\nROC-AUC (0.9986), PR-AUC (0.9173), Latency"]
        C5 --> D5
        D5 --> D6[("best_model.joblib\nXGBoost Tuned (11.51 ms/1k nhịp)")]
    end
```

### 3.2. Sơ đồ 2: Luồng Suy luận Thời gian thực & Cảnh báo trên Giao diện Web (Online Inference — `app/main.py`)

```mermaid
flowchart LR
    U1["Người dùng nạp tín hiệu\n(Chọn bản ghi MIT-BIH\nhoặc Upload file .csv)"] --> U2["Khử nhiễu Bandpass\n0.5 - 45 Hz (filtfilt)\n(denoising.py)"]
    U2 --> U3["Phát hiện đỉnh R\n(.atr hoặc find_peaks)\n& Cắt cửa sổ 250 mẫu"]
    U3 --> U4["Trích xuất 59 đặc trưng\nRR + QRS/T + Wavelet\n(extraction.py)"]
    U4 --> U5["Nạp feature_pipeline.joblib\nStandardScaler + PCA\n(59 -> 26 chiều)"]
    U5 --> U6["Nạp best_model.joblib\nXGBoost (Tuned)\nDự đoán nhãn + Xác suất %"]
    U6 --> U7["Giao diện Streamlit + Plotly\n- Vẽ sóng ECG zoom/pan\n- Đánh dấu màu đỉnh R (N,S,V,F,Q)\n- Thống kê BPM & Tỷ lệ %"]
    U6 --> U8{"Phát hiện nhịp\nnguy hiểm V hoặc S?"}
    U8 -->|"Có"| U9["CẢNH BÁO ĐỎ KHẨN CẤP\n(Hiển thị giây xuất hiện\n& Số lượng nhịp bất thường)"]
    U8 -->|"Không"| U10["Trạng thái Bình thường\n(Nhịp xoang ổn định - Xanh lá)"]
```

---

## 4. CHI TIẾT KỸ THUẬT CÁC MODULE

### 4.1. Module 1 – Tiền xử lý tín hiệu & Phân đoạn nhịp (`src/preprocessing/` — ĐÃ HOÀN THÀNH)
* **[data/download_mitbih.py](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/data/download_mitbih.py):** Tải tự động 44 bản ghi MIT-BIH chuẩn AAMI qua `wfdb`, tự kiểm tra file tồn tại tránh tải lại.
* **[src/preprocessing/denoising.py](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/src/preprocessing/denoising.py):** Bộ lọc thông dải Bandpass Butterworth bậc 4 ($0.5\text{--}45.0\text{ Hz}$) sử dụng `scipy.signal.filtfilt` (lọc hai chiều zero-phase) giúp đưa đường cơ sở về $0\text{ mV}$, khử nhiễu điện lưới/cơ mà giữ nguyên pha đỉnh R.
* **[src/preprocessing/segmentation.py](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/src/preprocessing/segmentation.py) & [eda.py](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/src/preprocessing/eda.py):** Chuẩn hóa kênh `MLII` (xử lý tự động bản ghi `114`), bỏ ký hiệu phi nhịp tim (`+, ~, |`), ánh xạ 5 lớp AAMI, cắt cửa sổ `[-90, +160]` mẫu quanh đỉnh R ($250\text{ mẫu/nhịp}$), tính sẵn `pre_rr_samples` và `post_rr_samples` trong từng bản ghi độc lập.
* **[src/preprocessing/run_pipeline.py](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/src/preprocessing/run_pipeline.py):** Xuất `data/processed/processed_beats.npz` (`84.6 MB`, `100,694 x 250`) và 4 biểu đồ `fig1`–`fig4`.

### 4.2. Module 2 – Trích xuất 59 đặc trưng, PCA & Hybrid SMOTE (`src/features/` — ĐÃ HOÀN THÀNH)
* **[src/features/extraction.py](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/src/features/extraction.py):** Trích xuất vector hóa 59 đặc trưng trên 100.694 nhịp chỉ trong `2.26 giây`:
  1. *Khoảng R-R (5 chiều):* `rr_pre_sec`, `rr_post_sec`, `rr_local10_sec` (trung bình trượt 10 nhịp cục bộ trong cùng bản ghi), `rr_ratio_pre_local` và `rr_ratio_post_pre`.
  2. *Hình thái phức bộ QRS & sóng T (12 chiều):* Biên độ $R, Q, S, T$, đỉnh-đỉnh QRS, độ rộng QRS (`morph_qrs_width_sec`), diện tích QRS, năng lượng toàn nhịp, độ dốc lên/xuống cực đại, Skewness và Kurtosis.
  3. *Biến đổi Wavelet rời rạc DWT (42 chiều):* Phân rã bằng họ sóng `db4` mức 4 (`pywt.wavedec`), lấy 22 hệ số xấp xỉ $cA_4$ + 20 chỉ số thống kê (MAV, Std, $\log_{10}\text{Energy}$, Normalized Shannon Entropy) trên 5 băng tần $(cA_4, cD_4, cD_3, cD_2, cD_1)$.
* **[src/features/dimensionality_imbalance.py](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/src/features/dimensionality_imbalance.py) & [run_features.py](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/src/features/run_features.py):**
  * Chia Stratified Train/Test (80/20) trước khi fit `StandardScaler` và `PCA(0.98)` (nén `59 -> 26 chiều`, giữ `98.06%` phương sai).
  * Cân bằng tập Train bằng Hybrid `RandomUnderSampler` (`N -> 25,000`) + `SMOTE` (`63,000` mẫu cân bằng).
  * Xuất `data/processed/train_test_features.npz` (`36.13 MB`, lưu kèm cả mảng chưa PCA & chưa SMOTE cho Ablation Study), `saved_models/feature_pipeline.joblib` và 2 biểu đồ `fig5`–`fig6`.

### 4.3. Module 3 & 4 – Huấn luyện Baseline, Hyperparameter Tuning & Ablation Study (`src/models/`)
* **[src/models/train_baseline.py](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/src/models/train_baseline.py) (ĐÃ HOÀN THÀNH):** Huấn luyện cấu hình cơ bản 4 mô hình (`k-NN`, `SVM RBF`, `Random Forest`, `XGBoost`), xuất `model_comparison.csv`, `per_class_f1.csv`, `fig7` và `fig8`.
* **[src/models/tune_and_evaluate.py](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/src/models/tune_and_evaluate.py) (ĐÃ HOÀN THÀNH):** Chạy `Stratified 5-Fold CV` (`GridSearchCV` cho k-NN, SVM; `RandomizedSearchCV` cho Random Forest, XGBoost) tối ưu theo `f1_macro`, tái huấn luyện trên toàn bộ `63,000` mẫu Train, đánh giá trên `20,139` mẫu Test, xuất `tuning_comparison.csv`, `tuned_per_class_f1.csv`, đường cong Multi-class `ROC-AUC / PR-AUC` (`fig11`), Confusion Matrix tối ưu (`fig12`) và cập nhật `saved_models/best_model.joblib` (XGBoost Tuned).
* **[src/models/ablation_study.py](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/src/models/ablation_study.py) (ĐÃ HOÀN THÀNH):** Chạy đối chứng `PCA vs. No-PCA` (`ablation_pca.csv`), 4 phương pháp xử lý mất cân bằng (`ablation_imbalance.csv`, `fig9_ablation_comparison.png`) và Top 15 `Feature Importance` (`feature_importance_top15.csv`, `fig10_feature_importance.png`).

### 4.4. Module 5 – Giao diện Trực quan hóa & Cảnh báo (`app/main.py` — Đào Trọng Công đang hoàn thiện)
* Tích hợp `denoising.py`, `extraction.py`, `feature_pipeline.joblib` và `best_model.joblib` lên Web App **Streamlit + Plotly**: hỗ trợ chọn bản ghi MIT-BIH hoặc upload `.csv`, vẽ sóng tương tác, đánh dấu đỉnh R theo màu, tính BPM và bật **Hộp Cảnh báo Đỏ** khi phát hiện nhịp `V` hoặc `S` vượt ngưỡng.

---

## 5. KẾT QUẢ THÍ NGHIỆM THỰC TẾ (EXPERIMENTAL RESULTS)

### 5.1. Danh mục các Biểu đồ & Bảng số liệu trong thư mục `results/`
1. [fig1_raw_ecg_10s_rpeaks.png](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/results/fig1_raw_ecg_10s_rpeaks.png) — 10 giây tín hiệu ECG thô (Record 200, MLII) kèm đỉnh R và nhãn gốc `.atr`.
2. [fig2_denoising_bandpass_comparison.png](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/results/fig2_denoising_bandpass_comparison.png) — Đối chiếu tín hiệu Trước và Sau khi lọc Bandpass Butterworth bậc 4 ($0.5\text{--}45\text{ Hz}$, `filtfilt`).
3. [fig3_5classes_beat_morphology.png](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/results/fig3_5classes_beat_morphology.png) — Hình thái sóng trung bình ($\pm 1\text{ Std}$) của 5 nhóm nhịp AAMI trên cửa sổ 250 mẫu.
4. [fig4_aami_class_distribution.png](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/results/fig4_aami_class_distribution.png) & [aami_class_distribution.csv](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/results/aami_class_distribution.csv) — Phân bố thực tế 100.694 nhịp tim (5 lớp AAMI).
5. [fig5_pca_explained_variance.png](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/results/fig5_pca_explained_variance.png) — Phương sai tích lũy PCA (`59 -> 26` chiều, giữ `98.06%`).
6. [fig6_smote_class_balance.png](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/results/fig6_smote_class_balance.png) — Phân bố tập Train Trước (`80,555`) và Sau Hybrid SMOTE (`63,000`).
7. [fig7_confusion_matrices_4models.png](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/results/fig7_confusion_matrices_4models.png) & [fig8_model_comparison_metrics.png](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/results/fig8_model_comparison_metrics.png) — Kết quả Baseline 4 mô hình (`model_comparison.csv`, `per_class_f1.csv`).
8. [fig9_ablation_comparison.png](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/results/fig9_ablation_comparison.png) & [fig10_feature_importance.png](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/results/fig10_feature_importance.png) — Kết quả Nghiên cứu đối chứng PCA/Imbalance (`ablation_pca.csv`, `ablation_imbalance.csv`) và Top 15 Feature Importance (`feature_importance_top15.csv`).
9. [fig11_roc_pr_curves.png](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/results/fig11_roc_pr_curves.png) — Đường cong Multi-class ROC-AUC (`0.9986`) & Precision-Recall PR-AUC (`0.9173`) của XGBoost (Tuned).
10. [fig12_tuned_cm.png](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/results/fig12_tuned_cm.png) — Ma trận nhầm lẫn ($5 \times 5$) của 4 mô hình sau Hyperparameter Tuning (`tuning_comparison.csv`, `tuned_per_class_f1.csv`).
11. *Đang bổ sung bởi Công (Giai đoạn 2 UI):* `ui_normal_demo.png`, `ui_alert_demo.png`.

### 5.2. Bảng so sánh Baseline vs. Tuned (5-Fold Stratified CV) trên Tập Test (20.139 nhịp)
*(Trích từ [results/tuning_comparison.csv](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/results/tuning_comparison.csv))*

| Mô hình (Model) | Siêu tham số tối ưu (5-Fold CV) | Base Acc | **Tuned Acc** | Base Macro F1 | **Tuned Macro F1** | Train (s) | Infer (ms / 1k nhịp) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **k-NN** | `k=3, metric='euclidean', weights='distance'` | 98.30% | **98.43%** | 75.28% | **76.30%** (+1.02%) | **0.01 s** | 109.85 ms |
| **SVM (RBF)** | `C=50.0, gamma='scale', kernel='rbf'` | 98.88% | **99.05%** | 81.48% | 81.03% (-0.45%) | 14.34 s | 1,248.87 ms |
| **Random Forest** | `n=200, max_depth=32, max_features=0.4` | 98.59% | **98.61%** | 86.01% | 80.68% (-5.33%) | 57.24 s | **6.99 ms** |
| **XGBoost** | `n=550, lr=0.15, depth=6, reg_lambda=3.0` | 98.88% | **98.92%** | 85.81% | **85.93%** (+0.12%) | 22.30 s | **11.51 ms** |

### 5.3. Bảng F1-Score chi tiết trên từng lớp AAMI sau Tuning ([results/tuned_per_class_f1.csv](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/results/tuned_per_class_f1.csv))

| Mô hình (Tuned) | F1 Lớp N (18,018) | F1 Lớp S (556) | F1 Lớp V (1,402) | F1 Lớp F (160) | F1 Lớp Q (3) | **TB 4 lớp chính (N, S, V, F)** | **Macro F1 (5 lớp)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **k-NN** | 99.21% | 89.47% | 96.16% | 73.15% | 23.53% | 89.50% | 76.30% |
| **SVM (RBF)** | **99.55%** | **91.88%** | **97.69%** | **82.70%** | 33.33% | **92.95%** | 81.03% |
| **Random Forest** | 99.31% | 90.68% | 95.53% | 77.88% | 40.00% | 90.85% | 80.68% |
| **XGBoost (Best)** | 99.48% | 91.52% | 96.85% | 81.82% | **60.00%** | 92.42% | **85.93%** |

* **Phân tích chuyên môn:**
  1. **XGBoost (Tuned)** là mô hình cân bằng xuất sắc nhất giữa độ chính xác và tốc độ: dẫn đầu **Macro F1 5 lớp (`85.93%`)**, bắt sạch `100%` lớp Q (`3/3`), đạt **Macro ROC-AUC = `0.9986`** và **Macro PR-AUC = `0.9173`** (`N: 0.9998`, `S: 0.9731`, `V: 0.9963`, `F: 0.8951`, `Q: 0.7222`), tốc độ suy luận chỉ **`11.51 ms / 1.000 nhịp`** $\rightarrow$ được chọn đóng gói thành `saved_models/best_model.joblib` cho Web UI.
  2. **SVM (RBF, Tuned `C=50`)** đạt kỷ lục **Accuracy `99.05%`** và dẫn đầu F1 trên cả 4 lớp chính `(N, S, V, F)` với trung bình **`92.95%`** (riêng lớp khó `F` đạt `82.70%`), tuy nhiên thời gian dự đoán quá chậm (`1,248.87 ms / 1k nhịp` — chậm gấp ~108 lần XGBoost) do số lượng Support Vectors lớn.
  3. **Hiện tượng lớp Q:** Trên 44 bản ghi chuẩn AAMI, lớp Q chỉ có 3 mẫu thực tế trong tập Test; chỉ cần lệch 1–2 ca báo động giả là F1 riêng lớp Q biến động mạnh (từ `66.67%` xuống `40.00%` ở Random Forest), lý giải vì sao báo cáo luôn trình bày song song cả **Macro F1 (5 lớp)**, **TB 4 lớp chính (N, S, V, F)** và **Macro ROC-AUC / PR-AUC**.

---

## 6. CẤU TRÚC SẢN PHẨM NỘP CUỐI KỲ (FINAL DELIVERABLES)

Chi tiết phân công xem tại [TASK_ASSIGNMENT.md](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/TASK_ASSIGNMENT.md). Hai tài liệu nộp cuối kỳ gồm:

1. **Báo cáo cuối kỳ `Group27_Baocao.pdf` (từ [Báo cáo final.tex](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/Báo%20cáo%20final.tex), mục tiêu 20–23 trang, tối đa 25 trang):**
   * Trang bìa (5 thành viên), Mục lục, Phân công công việc, Hộp liên kết GitHub Mã nguồn & Kết quả thực nghiệm.
   * **Chương 1:** Tổng quan bài toán, cơ sở y sinh sóng P-QRS-T & chuẩn AAMI EC57.
   * **Chương 2:** Bộ dữ liệu MIT-BIH & Tiền xử lý tín hiệu (Butterworth `filtfilt`, cắt nhịp 250 mẫu, `fig1`–`fig4`).
   * **Chương 3:** Trích xuất 59 đặc trưng (R-R, QRS/T, Wavelet `db4`), PCA 26 chiều & Hybrid SMOTE (`fig5`–`fig6`).
   * **Chương 4:** Cơ sở lý thuyết 4 mô hình (`k-NN`, `SVM`, `Random Forest`, `XGBoost`) & Độ đo đánh giá.
   * **Chương 5:** Thực nghiệm, Hyperparameter Tuning (`Baseline vs. Tuned`, `fig7`, `fig8`, `fig11`, `fig12`), Nghiên cứu đối chứng Ablation Study (`PCA`, `Imbalance`, `fig9`) & Feature Importance (`fig10`).
   * **Chương 6:** Ứng dụng Trực quan hóa & Cảnh báo bất thường Streamlit (Sơ đồ Online Inference + Ảnh chụp Demo).
   * **Chương 7:** Kết luận, Hạn chế, Hướng phát triển & Tài liệu tham khảo.
2. **Slide thuyết trình `Group27_Slide.pdf` (tối đa 15 slide, trình bày trong 10 phút):**
   * Thiết kế cô đọng theo đúng khung 15 slide đã liệt kê trong [TASK_ASSIGNMENT.md](file:///d:/20261/Nhập%20môn%20học%20máy/ECG-Arrhythmia-Classification/TASK_ASSIGNMENT.md), ưu tiên trực quan hóa bằng 2 sơ đồ kiến trúc và các biểu đồ từ `results/`.
