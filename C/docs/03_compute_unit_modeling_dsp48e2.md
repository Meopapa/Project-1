# Phần 3: Mô phỏng Khối Tính toán Phần cứng (MAC Array, Dataflow & DSP48E2)

Ở Phần 2, dữ liệu đã được nạp từ DDR4 vào BRAM/URAM theo từng tile. Phần này hướng dẫn cách biến các vòng lặp tính toán bên trong thành **kiến trúc phần cứng song song (PE Array / Systolic Array)** và cách ánh xạ lên khối nhân **DSP48E2** thực tế của chip `XCZU7EV` trên ZCU104.

---

## 1. Hiểu đúng về DSP48E2 trên ZCU104

Chip `XCZU7EV-2FFVC1156` có **1,728 DSP48E2 slices**. Mỗi slice chứa:

- Một bộ **pre-adder 27-bit** ($D \pm A$).
- Một bộ **nhân 27 × 18 bit có dấu** ($P_{mult} = (D \pm A) \times B$).
- Một bộ **cộng/tích lũy (accumulator) 48-bit**.

### Tối ưu cho mạng lượng tử hóa INT8

Nếu chỉ đặt 1 phép nhân `int8 × int8` vào 1 DSP48E2 thì rất lãng phí bộ nhân 27×18 bit. Với kỹ thuật **DSP Packing** (được sử dụng rộng rãi trong AMD DPUCZDX8G), ta ghép 2 trọng số 8-bit $(w_1, w_2)$ vào cổng **27-bit** cách nhau khoảng bit bảo vệ (`guard bits`), còn 1 đầu vào activation $x$ đưa vào cổng **18-bit**:

$$(w_1 \cdot 2^{18} + w_2) \times x = (w_1 \cdot x) \cdot 2^{18} + (w_2 \cdot x)$$

Kết quả: **1 slice DSP48E2 thực hiện được 2 phép nhân-cộng (MAC) INT8 mỗi chu kỳ** (khi dùng chung activation $x$, hoặc dùng kỹ thuật tương đương để tính song song 2 kênh đầu ra).

### Ngân sách tính toán thực tế trên ZCU104

| Cấu hình PE Array (song song) | Số MAC / chu kỳ | Số DSP48E2 (nếu 1 MAC/DSP) | Số DSP48E2 (nếu pack 2 MAC/DSP) | Hiệu năng tại 300 MHz |
| :---: | :---: | :---: | :---: | :---: |
| **8 × 8 = 64 PE** | 64 | 64 (~3.7%) | 32 (~1.9%) | 38.4 GOPS |
| **16 × 16 = 256 PE** | 256 | 256 (~14.8%) | 128 (~7.4%) | 153.6 GOPS |
| **32 × 16 = 512 PE** | 512 | 512 (~29.6%) | 256 (~14.8%) | 307.2 GOPS |
| **32 × 32 = 1,024 PE** | 1,024 | 1,024 (~59.3%) | 512 (~29.6%) | 614.4 GOPS |
| **64 × 32 = 2,048 PE** | 2,048 | Vượt 1,728 DSP | 1,024 (~59.3%) | 1.23 TOPS |

> **Khuyến nghị cho người mới bắt đầu:** Nên thử nghiệm mảng nhỏ trước (**8×8** hoặc **16×16**, 1 MAC/DSP) để code rõ ràng, dễ debug timing và routing trên Vivado. Sau khi luồng chạy ổn định mới tối ưu sang **DSP packing** hoặc mở rộng lên 1,024–2,048 MAC/chu kỳ.

---

## 2. Ba kiểu Dataflow phổ biến cho mảng PE

| Kiểu Dataflow | Dữ liệu giữ cố định tại PE | Dữ liệu di chuyển | Phù hợp nhất khi |
| :--- | :--- | :--- | :--- |
| **Output Stationary (OS)** | Tổng tích lũy cục bộ `acc` (32-bit) nằm yên trong thanh ghi PE | `input` và `weight` đi ngang/dọc qua mảng | Phổ biến nhất cho mô phỏng C và GEMM/Attention: ít tốn băng thông ghi trả `int32` về BRAM. |
| **Weight Stationary (WS)** | Trọng số `weight` (8-bit) giữ yên trong PE | `input` và tổng riêng phần `psum` đi qua mảng | Tốt khi batch lớn hoặc nhiều pixel dùng chung 1 bộ filter (Conv2D). |
| **Input Stationary (IS)** | `input` (8-bit) giữ yên trong PE | `weight` và `psum` di chuyển | Ít phổ biến hơn WS/OS trên FPGA vì trọng số thường cần tái sử dụng lớn hơn input đơn lẻ. |

---

## 3. Code C mô phỏng khối Compute Unit song song (Output Stationary)

Thay vì 3 vòng lặp `mi, ni, ki` thuần túy, ta tái cấu trúc phần tính toán để biểu diễn rõ **phần lặp theo thời gian (cycles)** và **phần chạy song song trong 1 chu kỳ (mảng PE `PE_M × PE_N`)**.

```c
#include <stdint.h>

#define PE_M 8    // Số hàng tính song song
#define PE_N 8    // Số cột tính song song

// Khối lõi mô phỏng 1 chu kỳ đồng hồ của mảng PE Output Stationary
// Trên FPGA, toàn bộ 2 vòng lặp trong cùng sẽ được UNROLL thành phần cứng song song
void pe_array_step(
    const int8_t  x_vec[PE_M],
    const int8_t  w_vec[PE_N],
    int32_t       pe_acc[PE_M][PE_N]
) {
    for (int m = 0; m < PE_M; m++) {
        for (int n = 0; n < PE_N; n++) {
            pe_acc[m][n] += (int32_t)x_vec[m] * (int32_t)w_vec[n];
        }
    }
}

// Chạy mảng PE qua toàn bộ chiều K của 1 khối con (PE_M x K_tile x PE_N)
uint64_t compute_subtile_os(
    const int8_t  bram_x[PE_M][64],
    const int8_t  uram_w[PE_N][64],
    int32_t       bram_acc[PE_M][PE_N],
    int           k_tile
) {
    int32_t pe_acc[PE_M][PE_N];

    // 1. Nạp giá trị tích lũy ban đầu vào thanh ghi của từng PE
    for (int m = 0; m < PE_M; m++) {
        for (int n = 0; n < PE_N; n++) {
            pe_acc[m][n] = bram_acc[m][n];
        }
    }

    // 2. Mỗi bước k tương ứng 1 chu kỳ tính toán song song (II = 1)
    uint64_t cycles = 0;
    for (int k = 0; k < k_tile; k++) {
        int8_t x_col[PE_M];
        int8_t w_col[PE_N];

        // Đọc vector song song (yêu cầu ARRAY_PARTITION trong HLS)
        for (int m = 0; m < PE_M; m++) x_col[m] = bram_x[m][k];
        for (int n = 0; n < PE_N; n++) w_col[n] = uram_w[n][k];

        pe_array_step(x_col, w_col, pe_acc);
        cycles++;
    }

    // 3. Ghi trả kết quả tích lũy về BRAM
    for (int m = 0; m < PE_M; m++) {
        for (int n = 0; n < PE_N; n++) {
            bram_acc[m][n] = pe_acc[m][n];
        }
    }

    return cycles;
}
```

### Quy tắc vàng về Bank bộ nhớ (Memory Banking)

Để 1 chu kỳ có thể đọc đồng thời `PE_M` phần tử từ `bram_x` và `PE_N` phần tử từ `uram_w`, các hàng `m = 0..PE_M-1` và `n = 0..PE_N-1` **không được nằm chung một khối BRAM/URAM đơn lẻ** (vì 1 khối BRAM chỉ có tối đa 2 cổng đọc/ghi mỗi chu kỳ). Trong C mô phỏng, việc tổ chức mảng 2 chiều `[PE_M][K]` và truy cập đồng loạt theo chỉ số `m` giúp bạn chuẩn bị sẵn tư duy để gắn `#pragma HLS ARRAY_PARTITION dim=1 complete` sau này.

---

## 4. Lưu ý khác biệt giữa CNN và Transformer/ViT trên ZCU104

| Đặc điểm | CNN (Conv2D) | Transformer / ViT (Self-Attention + MLP) |
| :--- | :--- | :--- |
| **Phép tính chủ đạo** | Tích chập không gian ($H \times W \times C_{in} \times C_{out} \times K^2$) | Nhân ma trận **GEMM** lớn ($Q, K, V$, Projection, MLP) và $Q \cdot K^T$ |
| **Phép toán phi tuyến** | Chủ yếu là `ReLU`, `LeakyReLU`, `MaxPool` (rất nhẹ trên FPGA) | **Softmax** (`exp` + chia), **LayerNorm** (`mean` + `var` + `sqrt`), **GELU** (cần LUT hoặc xấp xỉ đa thức/fixed-point) |
| **Áp lực bộ nhớ** | Line buffer kích thước nhỏ, tái sử dụng kernel cao | Ma trận attention trung gian $(L \times L)$ và trọng số MLP lớn; cần tận dụng tối đa **URAM 27 Mb** |
| **Hướng tối ưu trên C** | Mô phỏng Sliding Window / `im2col` + Line Buffer | Mô phỏng **Tiled GEMM** + khối **LUT xấp xỉ `exp` / `rsqrt`** bằng số nguyên |

---

## 5. Ước lượng độ trễ tổng thể từ bản mô phỏng C

Khi đã đếm được `total_compute_cycles` và `total_ddr_bytes` từ Phần 2 và Phần 3, bạn có thể ước tính nhanh độ trễ dự kiến trên ZCU104 ở xung nhịp `f_clk` (ví dụ `300 MHz`) và băng thông DDR4 thực tế `BW_eff` (thường đạt 60%–80% lý thuyết, khoảng `12–15 GB/s`):

$$T_{\text{compute}} = \frac{\text{total\_compute\_cycles}}{f_{\text{clk}}}$$

$$T_{\text{memory}} = \frac{\text{total\_ddr\_bytes}}{\text{BW}_{\text{eff}}}$$

- **Không có Ping-Pong:** $T_{\text{total}} \approx T_{\text{compute}} + T_{\text{memory}}$
- **Có Ping-Pong lý tưởng:** $T_{\text{total}} \approx \max(T_{\text{compute}}, T_{\text{memory}})$

---

## 6. Checklist hoàn thành Phần 3

- [ ] Đã chọn kích thước mảng PE `(PE_M, PE_N)` nằm trong ngân sách **1,728 DSP** của ZCU104.
- [ ] Đã tách rõ vòng lặp không gian (song song trong `pe_array_step`) và vòng lặp thời gian (`k`).
- [ ] Đã in được `T_compute`, `T_memory` và xác định nút cổ chai hiện tại là **Compute-bound** hay **Memory-bound**.
- [ ] Nếu làm Transformer/ViT, đã viết bản fixed-point hoặc LUT cho các hàm phi tuyến (`Softmax`, `LayerNorm`, `GELU`).
