# Báo cáo PTQ SNN/LIF-aware cho SpiLiFormer

- **Mode**: `qformat` | **W bits**: `8` | **U bits**: `16` | **`S_U = S_W`**: `False`
- **Weight granularity**: `per_channel` | **W outlier**: `mse` | **Act/U outlier**: `mse`
- **Beta mode**: `pow2` | **Calibration**: `256` mẫu (`train`)
- **Export dir**: `quantized_export/qformat_w8_u16`

## So sánh dung lượng nhị phân triển khai

| Hạng mục | MB | KB | Bytes | Tỷ lệ nén | Giảm (%) |
|---|---:|---:|---:|---:|---:|
| FP32 gốc (weights + prompts) | 4.6321 | 4743.28 | 4,857,120 | 1.00× | 0.00% |
| PTQ chỉ weights + prompts | 1.1580 | 1185.82 | 1,214,280 | 4.00× | 75.00% |
| PTQ đầy đủ (W + bias + rescale + prompts) | 1.1903 | 1218.88 | 1,248,128 | **3.89×** | **74.30%** |
| Tiết kiệm (chỉ weights + prompts) | 3.4741 | 3557.46 | 3,642,840 | — | — |
| Tiết kiệm (gói nhị phân đầy đủ) | 3.4418 | 3524.41 | 3,608,992 | — | — |

> Các file `.txt` kiểm tra (tách riêng, không dùng khi nạp triển khai): **11.2310 MB (11500.57 KB, 11,776,587 B)**.

## Kết quả kiểm thử mô hình SpiLiFormer trên RAF-DB

| Chỉ số | Giá trị |
|---|---:|
| Số mẫu (`test`) | 3,068 |
| FP32 Top-1 Acc (%) | 86.60 |
| PTQ Top-1 Acc (%) | 86.60 |
| Độ giảm ΔAcc (%) | +0.00 |
| Top-1 Agreement (%) | 91.46 |
| Logit Cosine Sim | 0.982269 |
| Logit MSE | 1.684070e-01 |
| Max Abs Diff | 3.992775 |

- **Khuyến nghị QAT**: `Không (đạt yêu cầu)`
