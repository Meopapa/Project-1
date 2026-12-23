# SpiLiFormer SNN/LIF-aware Post-Training Quantization (PTQ)

Dự án lượng tử hóa **Post-Training Quantization (PTQ)** thuần số nguyên hướng phần cứng (RTL/FPGA/ASIC) cho mạng Spiking Vision Transformer **SpiLiFormer** (`SpiLiFormer_Custom`) trên bài toán nhận diện cảm xúc khuôn mặt **RAF-DB** (7 lớp, `T = 4` bước thời gian).

---

## 1. Dự án này giải quyết bài toán gì?

SpiLiFormer kết hợp hai cơ chế đặc thù:
1. **Hai lượt suy luận có phản hồi (Two-pass Feedback)**:
   - **Pass 1**: ảnh đầu vào lặp `T = 4` bước, đi qua `patch_embed1..3`, `stage1..3`, sinh logits sơ bộ, tensor trung gian `tmp` và tín hiệu `feedback` từ `Decoder` dựa trên độ tương đồng cosine với `prompt` / `prompt_2`.
   - **Pass 2**: chạy lại `stage3` (`FB_LiDiff_Transformer`) kết hợp `feedback` vào nhánh `v_conv` của `FB_LiDiff_Attention`, rồi qua `head` ra logits cuối cùng.
2. **Mạng nơ-ron xung (`MultiStepLIFNode`)**:
   - Toàn bộ **36** nút LIF dùng `tau = 2.0`, `v_reset = 0.0`, `decay_input = True` ($\beta = 1 - 1/\tau = 0.5 = 2^{-1}$), có thể mô phỏng chính xác bằng dịch bit số nguyên (`k_beta = 1`, `input_shift_k = 1`) mà không cần nhân dấu phẩy động.
   - Trong **33** lớp `Conv1d`/`Conv2d`/`Linear`, chỉ có **3** lớp nhận đầu vào số thực liên tục (`patch_embed1.proj_conv`, `decoder.0.0.decoder_linear`, `head`); **30** lớp còn lại nhận spike/residual-spike nguyên $\{0, 1, \dots, K\}$ với $S_X = 1, Z_X = 0$ (không sai số lượng tử hóa đầu vào).

Mục tiêu của pipeline là **nén trọng số về `INT8`/`INT4`**, **lượng tử hóa điện thế màng LIF về `INT16`/`INT12`**, **loại bỏ hoàn toàn BatchNorm và phép tính FP32** khi suy luận phần cứng, đồng thời giữ nguyên độ chính xác so với mô hình FP32 gốc (`86.93%`).

---

## 2. Cấu trúc thư mục

```text
Quantize/
├── run_ptq.py                     # CLI entrypoint chạy trọn pipeline 5 bước
├── model/
│   ├── spiliformer.py             # Kiến trúc SpiLiFormer (đã sửa lỗi cộng đúp bias v_conv ở Pass 2)
│   ├── checkpoint-best.pth        # Checkpoint FP32 gốc (86.9296% trên RAF-DB test)
│   ├── config.yaml                # Cấu hình mô hình (SpiLiFormer_Custom, T=4, dim=192, depth=4, heads=4)
│   └── *.onnx / nano_model.pt     # Các bản export trung gian tham khảo
├── params/                        # 33 lớp Conv/Linear đã fold BatchNorm (FP32) + 2 prompt vectors
├── ptq/
│   ├── config.py                  # PTQConfig, hằng số phân loại lớp, kiểm tra tham số hợp lệ
│   ├── io.py                      # Nạp raw_fp32, đọc params/, fold BN, tạo DataLoader RAF-DB
│   ├── quant_math.py              # Tính range, Q-format 2^(-f), phân rã M0/n, MSE/KL/Percentile
│   ├── weight_quant.py            # Bước 2: Lượng tử hóa trọng số & prompt đối xứng (per-tensor/per-channel)
│   ├── calibration.py             # Bước 3: Calibrate X/Y liên tục và U_pre[t] cho 36 LIF
│   ├── hardware_params.py         # Bước 4: Hợp nhất INT32 q_bias, rescale (M0/n hoặc shift_k), q_vth
│   ├── int_sim.py                 # Bước 5a: Mô phỏng phần cứng số nguyên (QuantConvLinear, QuantLIFNode)
│   └── export.py                  # Bước 5b: Xuất gói nhị phân .bin + .txt kiểm tra + manifest.json
├── utils/
│   ├── onnx.py                    # Xuất checkpoint sang ONNX
│   └── params_export.py           # Xuất tensor từ checkpoint/ONNX ra params/
├── tests/
│   └── test_ptq.py                # 10 unit tests kiểm chứng toán học PTQ, LIF, folding v_conv, export
├── reports/                       # Báo cáo JSON/CSV/Markdown cho từng cấu hình thử nghiệm
│   ├── test_10_runs_stats.md      # Bảng đối chiếu 10 lượt baseline trước sửa vs kết quả sau sửa
│   ├── exp_qformat_w8_pc_mse/     # Báo cáo Q-Format W8/U16 (per_channel + mse)
│   ├── exp_linear_w8_pc_mse/      # Báo cáo Linear W8/U16 (per_channel + mse + --lif-pow2-scale)
│   └── exp_linear_w8_sueqsw/      # Báo cáo Linear W8/U16 (auto + --su-eq-sw)
└── quantized_export/              # Gói triển khai thuần số nguyên đã xuất
    ├── qformat_w8_u16/
    ├── linear_w8_u16/
    └── linear_w8_u16_sueqsw/
```

> **Phụ thuộc ngoài thư mục**: `ptq/io.py` và `utils/onnx.py` tự động thêm `/home/meopapa/main_data/PRJ1/server/raf_df_experiments/imagetnet_1k` vào `sys.path` để import `util.factory.Decoder`.

---

## 3. Pipeline PTQ 5 bước hoạt động như thế nào?

1. **Bước 1 — Nạp & xác minh fold BatchNorm (`ptq/io.py`)**:
   - Nạp mô hình gốc từ `model/checkpoint-best.pth`, đối chiếu khớp với `params/` và thay thế các lớp `BatchNorm1d`/`BatchNorm2d` bằng `nn.Identity()`.
2. **Bước 2 — Lượng tử hóa trọng số (`ptq/weight_quant.py`)**:
   - Hỗ trợ `INT8` / `INT4`, `per_tensor` / `per_channel` / `auto` (tự chuyển `per_channel` nếu tỷ lệ biên độ giữa các kênh `> 10.0`), chọn ngưỡng cắt outlier (`auto`, `none`, `percentile`, `mse`, `kl`).
3. **Bước 3 — Calibration (`ptq/calibration.py`)**:
   - Chạy two-pass trên 256 ảnh `train` để thu thập histogram cho 3 đầu vào liên tục, logits đầu ra `head`, và điện thế màng `U_pre[t]` của 36 nút LIF.
   - Với 4 nút `attn_lif`: tự động chọn `scale_u = 2^(-f_U)` lớn nhất mà vẫn giữ tối thiểu 20% headroom trên `INT16`/`INT12` (`q_vth = 512` cho `.tssa.attn_lif`, `q_vth = 256` cho `stage3.0.attn.attn_lif`).
   - Hỗ trợ `--lif-pow2-scale` (ép `scale_u = 2^(-f_U)` ở cả chế độ `linear`) và `--su-eq-sw` (đặt `S_U = S_W` để bỏ bước rescale khi thỏa điều kiện không tràn và `q_vth >= 2^lif_min_vth_bits`).
   - Ghi chẩn đoán `peak_q_u_abs`, `headroom_pct`, `would_clamp_peak` cho từng LIF.
4. **Bước 4 — Hợp nhất tham số phần cứng (`ptq/hardware_params.py`)**:
   - Tính `INT32 q_bias` (bù `Z_X` tự động cho `Linear`/padding=0 và xử lý biên cho `Conv` có padding).
   - Chế độ `linear`: phân rã hệ số rescale $M = (S_W \cdot S_X) / S_Y = M_0 \cdot 2^{-(31 + n)}$.
   - Chế độ `qformat`: tính số bit dịch phải $k = f_W + f_X - f_Y$ (không cần bộ nhân `M0`).
5. **Bước 5 — Mô phỏng số nguyên & Xuất gói triển khai (`ptq/int_sim.py`, `ptq/export.py`)**:
   - Thay toàn bộ `Conv`/`Linear` bằng `QuantConvLinear` (tích lũy `INT32`, shift/rescale số nguyên) và `MultiStepLIFNode` bằng `QuantLIFNode`.
   - Đánh giá đối chiếu với `folded_fp32` trên `3,068` ảnh `test` RAF-DB, rồi xuất `.bin`, `.txt` và `manifest.json`.

---

## 4. Những công việc trọng tâm đã thực hiện & Kết quả đạt được

### A. Sửa lỗi gốc rễ tụt accuracy khi fold BatchNorm
- **Vấn đề trước đó**: Ở Pass 2, `FB_LiDiff_Attention.forward()` gọi `self.v_conv` hai lần (`v_conv(x) + v_conv(fb)`). Khi fold `v_bn` vào `v_conv.bias`, bias bị cộng **2 lần**, làm `folded_fp32` tụt từ `86.93%` xuống `83.08%` (kéo toàn bộ PTQ xuống `~83%`).
- **Cách sửa**: Trong [spiliformer.py](file:///home/meopapa/main_data/PRJ1/Quantize/model/spiliformer.py#L155-L165), khi `isinstance(self.v_bn, nn.Identity)`, cộng spike trước `self.v_conv(x_for_qkv + fb_in)` để `b_fold` / `q_bias` chỉ áp dụng đúng 1 lần.

### B. Tối ưu tham số LIF thân thiện RTL
- Thay hardcode `scale_u = 1/16` và `1/64` ở `attn_lif` bằng lựa chọn động `2^(-f_U)`, nâng độ phân giải `q_vth` từ `8`/`32` lên `512`/`256`.
- Bổ sung `--lif-pow2-scale`, chốt bảo vệ `lif_min_vth_bits = 4` cho `--su-eq-sw`, và cảnh báo `would_clamp_peak`.

### C. Kết quả kiểm chứng trên toàn bộ `3,068` ảnh `test` RAF-DB (`W=INT8, U=INT16`)

| Mô hình / Cấu hình | Top-1 Acc trước (%) | Top-1 Acc sau (%) | ΔAcc vs Folded (%) | Agree vs Folded (%) | Cosine Sim | Dung lượng nhị phân |
|---|---:|---:|---:|---:|---:|---|
| `raw_fp32` (`checkpoint-best.pth`) | 86.9296 | **86.9296** | — | — | — | 4.6321 MB *(FP32)* |
| `folded_fp32` (`params/`) | 83.0834 | **86.6037** | `0.0000` | 100.00 | 1.000000 | 4.6321 MB *(FP32)* |
| `Q-Format (per_channel + mse)` | 83.1160 | **86.6037** | **+0.0000** | 91.46 | 0.982269 | **1.1903 MB** (`3.89×`, `-74.30%`) |
| `Linear (per_channel + mse + --lif-pow2-scale)` | 82.9531 | **86.8970** | **-0.2934** | 92.34 | 0.982622 | **1.2064 MB** (`3.84×`, `-73.95%`) |
| `Linear (auto + --su-eq-sw)` | — | **87.0600** | **-0.4563** | 92.76 | 0.982657 | **1.1799 MB** (`3.93×`, `-74.53%`) |

*(Chi tiết xem tại [reports/test_10_runs_stats.md](file:///home/meopapa/main_data/PRJ1/Quantize/reports/test_10_runs_stats.md).)*

---

## 5. Hướng dẫn chạy nhanh (Quick Start)

### Môi trường
- Python venv: `/home/meopapa/.venvs/spiliformer_rafdb/bin/python`
- Dataset RAF-DB mặc định: `/home/meopapa/main_data/PRJ1/server/Raf-df` (có thể đổi bằng `--data-dir`)

### 1) Chạy Unit Tests (`10` tests)
```bash
/home/meopapa/.venvs/spiliformer_rafdb/bin/python -m unittest tests/test_ptq.py -v
```

### 2) Chạy PTQ Q-Format (`W=INT8, U=INT16`, thuần dịch bit)
```bash
/home/meopapa/.venvs/spiliformer_rafdb/bin/python run_ptq.py \
  --mode qformat --bits 8 --u-bits 16 \
  --weight-granularity per_channel --outlier mse --act-outlier mse \
  --report-dir reports/exp_qformat_w8_pc_mse
```

### 3) Chạy PTQ Linear + Power-of-2 LIF Scale (`W=INT8, U=INT16`)
```bash
/home/meopapa/.venvs/spiliformer_rafdb/bin/python run_ptq.py \
  --mode linear --bits 8 --u-bits 16 --lif-pow2-scale \
  --weight-granularity per_channel --outlier mse --act-outlier mse \
  --report-dir reports/exp_linear_w8_pc_mse
```

### 4) Chạy PTQ Linear tối ưu `S_U = S_W` (`28/36` LIF bỏ rescale)
```bash
/home/meopapa/.venvs/spiliformer_rafdb/bin/python run_ptq.py \
  --mode linear --bits 8 --u-bits 16 --su-eq-sw \
  --report-dir reports/exp_linear_w8_sueqsw
```

---

## 6. Định dạng gói nhị phân xuất ra (`quantized_export/<tag>/`)

Mỗi thư mục export chứa:
- `manifest.json`: bảng chỉ mục toàn bộ lớp, hệ số lượng tử hóa, thống kê dung lượng và kết quả đánh giá.
- `lif_params.txt`: tham số số nguyên (`u_bits`, `scale_u`, `frac_bits_u`, `q_vth`, `k_beta`, `input_shift_k`, `su_eq_sw_applied`) cho toàn bộ 36 nút LIF.
- `<layer_name>/`:
  - `q_weight.bin`, `q_bias.bin` (và `rescale_m0.bin`, `rescale_shift.bin` với `linear`, hoặc `shift_k.bin` với `qformat`) dùng để nạp trực tiếp khi triển khai.
  - Các file `.txt` tương ứng (`q_weight.txt`, `q_bias.txt`, `activation_params.txt`, `rescale_*.txt` / `shift_k.txt`) phục vụ đọc kiểm tra cho kỹ sư RTL.
- `model.prompt/` và `model.prompt_2/`: hai vector prompt đã lượng tử hóa `q_tensor.bin` + `q_tensor.txt`.
