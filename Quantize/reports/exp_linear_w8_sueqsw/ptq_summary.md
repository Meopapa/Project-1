# Báo cáo PTQ SNN/LIF-aware cho SpiLiFormer

- **Mode**: `linear` | **W bits**: `8` | **U bits**: `16` | **`S_U = S_W`**: `True`
- **Weight granularity**: `auto` | **W outlier**: `auto` | **Act/U outlier**: `auto`
- **Beta mode**: `pow2` | **Calibration**: `256` mẫu (`train`)
- **Export dir**: `quantized_export/linear_w8_u16_sueqsw`

## So sánh dung lượng nhị phân triển khai

| Hạng mục | MB | KB | Bytes | Tỷ lệ nén | Giảm (%) |
|---|---:|---:|---:|---:|---:|
| FP32 gốc (weights + prompts) | 4.6321 | 4743.28 | 4,857,120 | 1.00× | 0.00% |
| PTQ chỉ weights + prompts | 1.1580 | 1185.82 | 1,214,280 | 4.00× | 75.00% |
| PTQ đầy đủ (W + bias + rescale + prompts) | 1.1799 | 1208.21 | 1,237,204 | **3.93×** | **74.53%** |
| Tiết kiệm (chỉ weights + prompts) | 3.4741 | 3557.46 | 3,642,840 | — | — |
| Tiết kiệm (gói nhị phân đầy đủ) | 3.4522 | 3535.07 | 3,619,916 | — | — |

> Các file `.txt` kiểm tra (tách riêng, không dùng khi nạp triển khai): **11.1042 MB (11370.74 KB, 11,643,639 B)**.

## Kết quả kiểm thử mô hình SpiLiFormer trên RAF-DB

| Chỉ số | Giá trị |
|---|---:|
| Số mẫu (`test`) | 3,068 |
| FP32 Top-1 Acc (%) | 86.60 |
| PTQ Top-1 Acc (%) | 87.06 |
| Độ giảm ΔAcc (%) | -0.46 |
| Top-1 Agreement (%) | 92.76 |
| Logit Cosine Sim | 0.982657 |
| Logit MSE | 1.689120e-01 |
| Max Abs Diff | 3.614492 |

- **Khuyến nghị QAT**: `Không (đạt yêu cầu)`
