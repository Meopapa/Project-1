# Báo cáo PTQ SNN/LIF-aware cho SpiLiFormer

- **Mode**: `linear` | **W bits**: `8` | **U bits**: `16` | **`S_U = S_W`**: `False`
- **Weight granularity**: `per_channel` | **W outlier**: `mse` | **Act/U outlier**: `mse`
- **Beta mode**: `pow2` | **Calibration**: `256` mẫu (`train`)
- **Export dir**: `quantized_export/linear_w8_u16`

## So sánh dung lượng nhị phân triển khai

| Hạng mục | MB | KB | Bytes | Tỷ lệ nén | Giảm (%) |
|---|---:|---:|---:|---:|---:|
| FP32 gốc (weights + prompts) | 4.6321 | 4743.28 | 4,857,120 | 1.00× | 0.00% |
| PTQ chỉ weights + prompts | 1.1580 | 1185.82 | 1,214,280 | 4.00× | 75.00% |
| PTQ đầy đủ (W + bias + rescale + prompts) | 1.2064 | 1235.40 | 1,265,052 | **3.84×** | **73.95%** |
| Tiết kiệm (chỉ weights + prompts) | 3.4741 | 3557.46 | 3,642,840 | — | — |
| Tiết kiệm (gói nhị phân đầy đủ) | 3.4257 | 3507.88 | 3,592,068 | — | — |

> Các file `.txt` kiểm tra (tách riêng, không dùng khi nạp triển khai): **11.2789 MB (11549.64 KB, 11,826,832 B)**.

## Kết quả kiểm thử mô hình SpiLiFormer trên RAF-DB

| Chỉ số | Giá trị |
|---|---:|
| Số mẫu (`test`) | 3,068 |
| FP32 Top-1 Acc (%) | 86.60 |
| PTQ Top-1 Acc (%) | 86.90 |
| Độ giảm ΔAcc (%) | -0.29 |
| Top-1 Agreement (%) | 92.34 |
| Logit Cosine Sim | 0.982622 |
| Logit MSE | 1.663519e-01 |
| Max Abs Diff | 4.470377 |

- **Khuyến nghị QAT**: `Không (đạt yêu cầu)`
