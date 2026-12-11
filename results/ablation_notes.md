# GHI CHÚ PHÂN TÍCH NGHIÊN CỨU ĐỐI CHỨNG (ABLATION STUDY) & ĐỘ QUAN TRỌNG ĐẶC TRƯNG

- **Người thực hiện:** Nguyễn Sỹ Vinh (MSSV: `20235875`) — Nhánh `Vinh`
- **Mục đích:** Nội dung nhận xét chuẩn hóa (~1 trang) để đưa trực tiếp vào **Báo cáo cuối kỳ (`Group27_Baocao.pdf`)** và **Slide 11–12 (`Group27_Slide.pdf`)**.
- **Tệp dữ liệu & biểu đồ đính kèm:**
  - `results/ablation_pca.csv`
  - `results/ablation_imbalance.csv`
  - `results/feature_importance_top15.csv`
  - `results/fig9_ablation_comparison.png`
  - `results/fig10_feature_importance.png`

---

## 1. Thí nghiệm 1: Hiệu quả của Giảm chiều PCA (26D) so với Đặc trưng gốc No-PCA (59D)

*(Tham chiếu bảng `ablation_pca.csv` và Hình `fig9_ablation_comparison.png` – Panel a)*

| Mô hình | PCA (26D) — Acc / Macro F1 | No-PCA (59D) — Acc / Macro F1 | Thời gian Train (PCA vs. No-PCA) | Thời gian Suy luận (ms / 1k nhịp) |
| :--- | :---: | :---: | :---: | :---: |
| **k-NN** | 98.30% / 75.28% | 98.34% / 75.87% | 0.00s vs. 0.00s | **96.35** vs. 125.12 |
| **SVM (RBF)** | 98.88% / 81.48% | 99.00% / 82.19% | **11.93s** vs. 14.81s | **369.91** vs. 423.07 |
| **Random Forest** | 98.61% / **86.06%** | 99.16% / 85.32% | **17.38s** vs. 24.46s | 9.16 vs. 8.90 |
| **XGBoost** | 98.90% / 85.05% | **99.34% / 89.32%** | **9.97s** vs. 19.01s | **8.01** vs. 8.31 |

**Nhận xét chính:**
- **Lợi ích rõ rệt về tốc độ và chi phí tính toán:** Giảm **55.9% số chiều** (`59 → 26`, giữ `98.06%` phương sai) giúp rút ngắn đáng kể thời gian huấn luyện trên mọi mô hình (**XGBoost giảm 47.6%**, **Random Forest giảm 29.0%**, **SVM giảm 19.4%**), đồng thời tăng tốc suy luận cho các mô hình dựa trên khoảng cách (**k-NN nhanh hơn 23.0%**, **SVM nhanh hơn 12.6%**).
- **Sự đánh đổi (Trade-off) theo họ mô hình:** Với `k-NN`, `SVM` và `Random Forest`, PCA giữ hiệu năng tương đương (thậm chí `Random Forest` tăng nhẹ Macro F1 từ `85.32%` lên `86.06%`). Riêng với **XGBoost**, sử dụng trực tiếp 59 đặc trưng gốc (`No-PCA`) đạt kết quả vượt trội (**Accuracy 99.34%**, **Macro F1 89.32%**, cao hơn PCA `+4.27%`). Nguyên nhân là các mô hình cây tăng cường (Gradient Boosted Trees) khai thác ngưỡng cắt trục tọa độ trực tiếp trên từng đặc trưng sinh lý học độc lập hiệu quả hơn so với các trục tổ hợp tuyến tính của PCA.
- **Kết luận triển khai:** PCA (`26D`) rất phù hợp cho pipeline chuẩn hóa chung giúp so sánh nhanh đa mô hình (đặc biệt khi có `SVM`/`k-NN`) và giảm bộ nhớ lưu trữ; trong hướng mở rộng thực tế cho riêng **XGBoost**, bỏ PCA có thể đẩy Macro F1 lên gần `90%` mà thời gian suy luận vẫn dưới `9 ms / 1,000 nhịp`.

---

## 2. Thí nghiệm 2: So sánh 4 Kỹ thuật Xử lý Mất cân bằng Lớp (trên XGBoost)

*(Tham chiếu bảng `ablation_imbalance.csv` và Hình `fig9_ablation_comparison.png` – Panel b)*

| Chiến lược xử lý mất cân bằng | Số mẫu Train | Accuracy (%) | Macro F1 (%) | Macro Recall (%) | F1 lớp hiếm (`S / V / F / Q`) | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Unbalanced (Raw)** | 80,555 | 99.04 | 74.37 | 71.92 | 90.6 / 97.4 / 84.3 / **0.0** | 9.11 |
| **2. Class Weight (Balanced)** | 80,555 | 99.11 | 75.21 | 74.70 | 92.4 / 97.2 / 86.8 / **0.0** | 10.12 |
| **3. Pure SMOTE** | 360,350 | 99.02 | 83.04 | 88.60 | 92.8 / 97.4 / 81.1 / 44.4 | 39.48 |
| **4. Hybrid SMOTE + RUS (Đề xuất)** | **63,000** | 98.90 | **85.05** | **95.19** | 91.6 / 96.8 / 82.9 / **54.6** | **9.99** |

**Nhận xét chính:**
- **Bẫy Accuracy khi không cân bằng:** Kịch bản *Unbalanced* và *Class Weight* đều cho Accuracy rất cao (`~99.1%`), nhưng **bỏ sót hoàn toàn lớp cực hiếm `Q` (`F1_Q = 0.0%`)**, kéo `Macro F1` tụt xuống chỉ còn `74.37% – 75.21%` và `Macro Recall` dưới `75%`. Điều này khẳng định chỉ tăng trọng số phạt (`class_weight`) là không đủ khi lớp thiểu số chỉ có `12` mẫu huấn luyện.
- **Hạn chế của Pure SMOTE:** Sinh mẫu toàn phần lên bằng lớp đa số `N` (`72,070` mẫu/lớp) làm tập huấn luyện phình to lên **360,350 mẫu** (gấp `5.7x` phương pháp đề xuất), khiến thời gian huấn luyện vọt lên **`39.48s`** (gấp `4x`), đồng thời dễ tạo nhiễu biên khiến `F1_F` giảm nhẹ xuống `81.1%`.
- **Ưu thế toàn diện của Hybrid SMOTE + RandomUnderSampler (Đề xuất):** Kết hợp giảm nhẹ lớp đa số `N` xuống `25,000` mẫu và tăng có kiểm soát 4 lớp thiểu số giúp đạt **Macro F1 cao nhất (`85.05%`, tăng `+10.68%` so với dữ liệu gốc)** và **Macro Recall cao nhất (`95.19%`, tăng `+23.27%`)**, giảm thiểu tối đa bỏ sót ca rối loạn nhịp nguy hiểm trong khi giữ thời gian huấn luyện chỉ **`9.99s`** (nhanh gấp **4 lần** Pure SMOTE).

---

## 3. Thí nghiệm 3: Phân tích Độ quan trọng Đặc trưng & Ý nghĩa Y sinh (Feature Importance)

*(Tham chiếu bảng `feature_importance_top15.csv` và Hình `fig10_feature_importance.png`)*

- **Đóng góp cân bằng từ cả 3 miền đặc trưng:** Trong **Top 15** đặc trưng quan trọng nhất (XGBoost trên 59 đặc trưng gốc), tỷ lệ phân bổ cực kỳ hài hòa gồm đúng **5 đặc trưng Wavelet `db4`**, **5 đặc trưng khoảng R-R** (toàn bộ 5/5 đặc trưng R-R đều lọt Top 15) và **5 đặc trưng Hình thái sóng QRS/T**. Điều này chứng minh thiết kế đặc trưng đa miền của nhóm là chặt chẽ và không dư thừa.
- **Nhóm Wavelet `db4` dẫn đầu (`dwt_cA4_std = 0.1792`, `dwt_cA4_log_energy = 0.0735`):** Hệ số xấp xỉ mức 4 (`cA4`, tương ứng băng tần thấp `0–11.25 Hz`) nắm bắt năng lượng và độ biến thiên chủ đạo của phức bộ QRS–T, cực kỳ nhạy với sự biến dạng biên độ/tần số của nhịp ngoại tâm thu thất (`V`) và nhịp hỗn hợp (`F`).
- **Nhóm Khoảng R-R quyết định nhận diện rối loạn nhịp (`rr_ratio_post_pre`, `rr_post_sec`, `rr_ratio_pre_local`, `rr_pre_sec`, `rr_local10_sec`):** Khớp hoàn toàn với sinh lý học tim mạch — các nhịp ngoại tâm thu (`S`, `V`) đặc trưng bởi việc đến sớm bất thường (`rr_pre` ngắn so với nhịp cục bộ `rr_local10`) kèm theo khoảng nghỉ bù phía sau (`rr_post` dài, làm `rr_ratio_post_pre` tăng đột biến).
- **Nhóm Hình thái sóng (`morph_kurtosis`, `morph_qrs_area`, `morph_r_amp`, `morph_qrs_width_sec`, `morph_beat_energy`):** Phản ánh trực tiếp đặc trưng lâm sàng rằng phức bộ QRS của nhịp `V` thường **giãn rộng (`> 120 ms`), diện tích lớn và hình dạng nhọn/dị dạng** khác biệt hoàn toàn so với nhịp bình thường (`N`) và nhịp trên thất (`S`).

---

### 💡 Gợi ý 3 ý chốt ngắn gọn để Tuấn đưa vào Slide 11 & 12:
1. **Slide 11 (PCA & Imbalance — `fig9`):** PCA giảm 56% chiều & cắt 20–48% thời gian train; **Hybrid SMOTE + RUS** tăng Macro F1 từ `74.4% → 85.1%` (+10.7%), Macro Recall đạt `95.2%` và nhanh gấp **4×** Pure SMOTE.
2. **Slide 12 (Feature Importance — `fig10`):** Top 15 phân bổ đều **5 Wavelet + 5 R-R + 5 Hình thái**; dẫn đầu là năng lượng/độ lệch chuẩn Wavelet `cA4` (`0.179`) và tỷ lệ khoảng R-R (`rr_ratio_post_pre`), hoàn toàn khớp cơ chế sinh lý tim mạch.
