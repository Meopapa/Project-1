# Thống kê Benchmark 30 lượt trên RAF-DB (Sau khi sửa `v_conv` Pass 2 + Tối ưu LIF)

- **Thời gian bắt đầu**: `2026-12-20 17:03:05` | **Cập nhật lần cuối**: `2026-12-20 17:16:33`
- **Tiến độ**: `2/30` lượt hoàn tất (`12/150` phép đánh giá mô hình)
- **Thiết bị**: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` | **Dataset split**: `test` (`3,068` ảnh, `batch_size=16`, `num_workers=4`)
- **Các mô hình kiểm thử**:
  1. `raw_fp32`: Mô hình FP32 gốc nguyên bản nạp từ [checkpoint-best.pth](file:///home/meopapa/main_data/PRJ1/Quantize/model/checkpoint-best.pth)
  2. `folded_fp32`: Mô hình FP32 đã gộp BatchNorm từ `params/` (mốc tham chiếu trực tiếp của PTQ)
  3. `qformat_w8_u16`: PTQ Q-Format (`W=INT8, U=INT16, per_channel, mse`), khớp [quantized_export/qformat_w8_u16](file:///home/meopapa/main_data/PRJ1/Quantize/quantized_export/qformat_w8_u16)
  4. `linear_w8_u16`: PTQ Linear (`W=INT8, U=INT16, per_channel, mse, --lif-pow2-scale`), khớp [quantized_export/linear_w8_u16](file:///home/meopapa/main_data/PRJ1/Quantize/quantized_export/linear_w8_u16)
  5. `linear_w8_u16_sueqsw`: PTQ Linear (`W=INT8, U=INT16, auto, --su-eq-sw`), khớp [quantized_export/linear_w8_u16_sueqsw](file:///home/meopapa/main_data/PRJ1/Quantize/quantized_export/linear_w8_u16_sueqsw)

## 1. Bảng tổng hợp thống kê (`Mean ± Std [Min .. Max]`)

| Mô hình | Số lượt | Đúng / Tổng | Top-1 Acc (%) | Loss | Thời gian / lượt (s) | Độ trễ (ms/ảnh) | Tốc độ (ảnh/s) | VRAM đỉnh (MB) | Agree vs Gốc (%) | Agree vs Folded (%) | Dung lượng nhị phân |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Bản gốc FP32 (checkpoint-best.pth) | 3 | 2667/3068 | 86.9296 ± 0.0000 [86.9296..86.9296] | 0.472744 ± 0.000000 | 51.83 ± 6.34 [44.50..55.54] | 16.89 ± 2.07 | 59.84 ± 7.88 | 1171.9 (max 1175.4) | 100.00 ± 0.00 | 93.61 ± 0.00 | 4.6321 MB (FP32 weights+prompts) |
| FP32 BN-folded (params/, mốc PTQ) | 3 | 2657/3068 | 86.6037 ± 0.0000 [86.6037..86.6037] | 0.472862 ± 0.000000 | 50.56 ± 6.18 [43.42..54.13] | 16.48 ± 2.01 | 61.34 ± 8.06 | 1171.6 (max 1172.0) | 93.61 ± 0.00 | 100.00 ± 0.00 | 4.6321 MB (FP32 weights+prompts) |
| Q-Format INT8/U16 (per_channel + mse) | 2 | 2657/3068 | 86.6037 ± 0.0000 [86.6037..86.6037] | 0.479833 ± 0.000000 | 218.36 ± 0.32 [218.13..218.59] | 71.17 ± 0.10 | 14.05 ± 0.02 | 2517.8 (max 2517.8) | 91.92 ± 0.00 | 91.46 ± 0.00 | 1.1903 MB (3.89×, -74.30%) |
| Linear INT8/U16 (per_channel + mse + --lif-pow2-scale) | 2 | 2666/3068 | 86.8970 ± 0.0000 [86.8970..86.8970] | 0.484669 ± 0.000000 | 214.63 ± 27.25 [195.36..233.90] | 69.96 ± 8.88 | 14.41 ± 1.83 | 3105.8 (max 3105.8) | 92.18 ± 0.00 | 92.34 ± 0.00 | 1.2064 MB (3.84×, -73.95%) |
| Linear INT8/U16 (auto + --su-eq-sw) | 2 | 2671/3068 | 87.0600 ± 0.0000 [87.0600..87.0600] | 0.470215 ± 0.000000 | 174.80 ± 28.65 [154.55..195.06] | 56.98 ± 9.34 | 17.79 ± 2.92 | 2811.7 (max 2811.7) | 91.95 ± 0.00 | 92.76 ± 0.00 | 1.1799 MB (3.93×, -74.53%) |

## 2. Độ tương đồng Logits (`Mean ± Std`)

| Mô hình | Cos Sim vs Gốc | MSE vs Gốc | MaxDiff vs Gốc | Cos Sim vs Folded | MSE vs Folded | MaxDiff vs Folded |
|---|---:|---:|---:|---:|---:|---:|
| Bản gốc FP32 (checkpoint-best.pth) | 1.000000 ± 0.000000 | 0.0000e+00 ± 0.00e+00 | 0.0000 ± 0.0000 | 0.988721 ± 0.000000 | 1.0720e-01 ± 0.00e+00 | 4.2550 ± 0.0000 |
| FP32 BN-folded (params/, mốc PTQ) | 0.988721 ± 0.000000 | 1.0720e-01 ± 0.00e+00 | 4.2550 ± 0.0000 | 1.000000 ± 0.000000 | 0.0000e+00 ± 0.00e+00 | 0.0000 ± 0.0000 |
| Q-Format INT8/U16 (per_channel + mse) | 0.981657 ± 0.000000 | 1.7445e-01 ± 0.00e+00 | 3.9077 ± 0.0000 | 0.982269 ± 0.000000 | 1.6841e-01 ± 0.00e+00 | 3.9928 ± 0.0000 |
| Linear INT8/U16 (per_channel + mse + --lif-pow2-scale) | 0.982590 ± 0.000000 | 1.6611e-01 ± 0.00e+00 | 4.1609 ± 0.0000 | 0.982622 ± 0.000000 | 1.6635e-01 ± 0.00e+00 | 4.4704 ± 0.0000 |
| Linear INT8/U16 (auto + --su-eq-sw) | 0.982140 ± 0.000000 | 1.7357e-01 ± 0.00e+00 | 3.8050 ± 0.0000 | 0.982657 ± 0.000000 | 1.6891e-01 ± 0.00e+00 | 3.6145 ± 0.0000 |

## 3. Chi tiết từng lần chạy test

| Lượt | Mô hình | Đúng / Tổng | Top-1 Acc (%) | Loss | Thời gian (s) | Độ trễ (ms/ảnh) | Tốc độ (ảnh/s) | VRAM (MB) | Agree vs Gốc (%) | Cos vs Gốc | Agree vs Folded (%) | Cos vs Folded | MSE vs Folded |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Bản gốc FP32 | 2667/3068 | 86.9296 | 0.472744 | 55.45 | 18.07 | 55.33 | 1175.4 | 100.00 | 1.000000 | 93.61 | 0.988721 | 1.0720e-01 |
| 1 | FP32 BN-folded | 2657/3068 | 86.6037 | 0.472862 | 54.13 | 17.64 | 56.68 | 1172.0 | 93.61 | 0.988721 | 100.00 | 1.000000 | 0.0000e+00 |
| 1 | Q-Format INT8/U16 | 2657/3068 | 86.6037 | 0.479833 | 218.13 | 71.10 | 14.06 | 2517.8 | 91.92 | 0.981657 | 91.46 | 0.982269 | 1.6841e-01 |
| 1 | Linear INT8/U16 (pow2) | 2666/3068 | 86.8970 | 0.484669 | 233.90 | 76.24 | 13.12 | 3105.8 | 92.18 | 0.982590 | 92.34 | 0.982622 | 1.6635e-01 |
| 1 | Linear INT8/U16 (su=sw) | 2671/3068 | 87.0600 | 0.470215 | 195.06 | 63.58 | 15.73 | 2811.7 | 91.95 | 0.982140 | 92.76 | 0.982657 | 1.6891e-01 |
| 2 | Bản gốc FP32 | 2667/3068 | 86.9296 | 0.472744 | 55.54 | 18.10 | 55.24 | 1170.1 | 100.00 | 1.000000 | 93.61 | 0.988721 | 1.0720e-01 |
| 2 | FP32 BN-folded | 2657/3068 | 86.6037 | 0.472862 | 54.11 | 17.64 | 56.70 | 1172.0 | 93.61 | 0.988721 | 100.00 | 1.000000 | 0.0000e+00 |
| 2 | Q-Format INT8/U16 | 2657/3068 | 86.6037 | 0.479833 | 218.59 | 71.25 | 14.04 | 2517.8 | 91.92 | 0.981657 | 91.46 | 0.982269 | 1.6841e-01 |
| 2 | Linear INT8/U16 (pow2) | 2666/3068 | 86.8970 | 0.484669 | 195.36 | 63.68 | 15.70 | 3105.8 | 92.18 | 0.982590 | 92.34 | 0.982622 | 1.6635e-01 |
| 2 | Linear INT8/U16 (su=sw) | 2671/3068 | 87.0600 | 0.470215 | 154.55 | 50.37 | 19.85 | 2811.7 | 91.95 | 0.982140 | 92.76 | 0.982657 | 1.6891e-01 |
| 3 | Bản gốc FP32 | 2667/3068 | 86.9296 | 0.472744 | 44.50 | 14.51 | 68.94 | 1170.1 | 100.00 | 1.000000 | 93.61 | 0.988721 | 1.0720e-01 |
| 3 | FP32 BN-folded | 2657/3068 | 86.6037 | 0.472862 | 43.42 | 14.15 | 70.65 | 1170.8 | 93.61 | 0.988721 | 100.00 | 1.000000 | 0.0000e+00 |
