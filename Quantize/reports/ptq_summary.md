# Báo cáo PTQ SNN/LIF-aware cho SpiLiFormer

- **Mode**: `linear` | **W bits**: `8` | **U bits**: `16` | **`S_U = S_W`**: `False`
- **Weight granularity**: `auto` | **W outlier**: `auto` | **Act/U outlier**: `auto`
- **Beta mode**: `pow2` | **Calibration**: `256` mẫu (`train`)
- **Export dir**: `quantized_export/linear_w8_u16`
- **Dung lượng FP32 gốc (weights+prompts)**: `4,857,120` bytes
- **Dung lượng nhị phân sau PTQ (W+bias+rescale+prompts)**: `1,237,204` bytes (**3.93×**)

## Kết quả kiểm thử trên RAF-DB

| Chỉ số | Pass 1 | Pass 2 |
|---|---:|---:|
| FP32 Top-1 Acc (%) | 85.85 | 82.95 |
| PTQ Top-1 Acc (%) | 85.66 | 82.82 |
| Độ giảm ΔAcc (%) | +0.20 | +0.13 |
| Top-1 Agreement (%) | 91.85 | 90.29 |
| Logit Cosine Sim | 0.984898 | 0.985207 |
| Logit MSE | 1.443574e-01 | 2.189262e-01 |
| Max Abs Diff | 3.561087 | 4.155843 |

- **Samples**: `3068`
- **Khuyến nghị QAT**: `Không (đạt yêu cầu)`
