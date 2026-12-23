# Phần 2: Mô phỏng Hệ thống Bộ nhớ ZCU104 (DDR4, URAM, BRAM, DMA & Tiling)

Sau khi bản **Golden Model** (Phần 1) đã chạy đúng, bước tiếp theo là biến cách truy cập bộ nhớ của code C trở nên giống hệt phần cứng thật trên bo mạch **ZCU104 (`XCZU7EV-2FFVC1156`)**. Mục tiêu là kiểm soát chặt **dung lượng on-chip**, mô phỏng **truyền burst qua DMA/AXI**, áp dụng **Tiling**, **Double Buffering (Ping-Pong)**, và đo được **tổng băng thông DDR4 tiêu thụ**.

---

## 1. Bản đồ Bộ nhớ ZCU104 cần ánh xạ vào code C

| Tầng nhớ trên ZCU104 | Dung lượng thật | Băng thông / Độ trễ | Biểu diễn tương đương trong C |
| :--- | :---: | :--- | :--- |
| **PS-Side DDR4** (hàn sẵn) | **2 GB** (64-bit, DDR4-2400) | Lý thuyết tối đa **19.2 GB/s**, độ trễ cao (~chục đến trăm chu kỳ) | Mảng lớn bên ngoài kernel (`ddr_input`, `ddr_weight`, `ddr_output`) |
| **PL UltraRAM (URAM)** | **96 khối × 288 Kb = 3,456 KB (~3.38 MiB)** | Rất nhanh, dual-port đồng bộ, không init từ bitstream | `static int8_t uram_weight_buf[...]` (chứa tile weights lớn, activation/KV-cache) |
| **PL Block RAM (BRAM)** | **312 khối × 36 Kb = 1,404 KB (~1.37 MiB)** | Rất nhanh, true dual-port, hỗ trợ FIFO cứng | `static int8_t bram_in_buf[...]` / `bram_out_buf[...]` (buffer đầu vào/ra, bias) |
| **Distributed RAM (LUTRAM)** | **~6.2 Mb (~775 KB)** | 1 chu kỳ, trích từ SLICEM LUT | Buffer rất nhỏ, thanh ghi trượt (line buffer) |
| **Thanh ghi (Registers/FF)** | **460,800 FF** | 0 chu kỳ chờ (sát ALU/DSP) | Biến cục bộ `acc`, thanh ghi lưu tạm đầu ra của từng PE |

> **Lưu ý phần cứng ZCU104:** Bo mạch xuất xưởng chỉ có **2 GB PS DDR4** và **không gắn sẵn PL DDR4 SODIMM** ở khe J1. Do đó trong bản mô phỏng mặc định, mọi dữ liệu off-chip đều đi qua PS DDR4 (qua cổng AXI HP/HPC của Zynq UltraScale+).

---

## 2. Mô hình hóa bộ đếm hiệu năng (Memory Profiler)

Thêm một `struct` toàn cục nhỏ để tự động thống kê mọi lần đọc/ghi bộ nhớ và số byte di chuyển giữa DDR4 và BRAM/URAM:

```c
#include <stdint.h>
#include <stdio.h>

typedef struct {
    uint64_t ddr_read_bytes;
    uint64_t ddr_write_bytes;
    uint64_t dma_load_calls;
    uint64_t dma_store_calls;
    uint64_t mac_ops;
} MemStats;

static MemStats g_stats = {0};

static inline void reset_stats(void) {
    g_stats.ddr_read_bytes  = 0;
    g_stats.ddr_write_bytes = 0;
    g_stats.dma_load_calls  = 0;
    g_stats.dma_store_calls = 0;
    g_stats.mac_ops         = 0;
}

static inline void print_stats(double peak_ddr_bw_GBs, double clock_MHz) {
    uint64_t total_dram_bytes = g_stats.ddr_read_bytes + g_stats.ddr_write_bytes;
    double ops = 2.0 * (double)g_stats.mac_ops; // 1 MAC = 2 OP (1 nhân + 1 cộng)
    double ai = (total_dram_bytes > 0) ? (ops / (double)total_dram_bytes) : 0.0;
    double min_dram_time_us = (total_dram_bytes / (peak_ddr_bw_GBs * 1e9)) * 1e6;

    printf("=== THONG KE BO NHO & TINH TOAN ===\n");
    printf("DDR Read : %llu bytes (%llu lan DMA)\n",
           (unsigned long long)g_stats.ddr_read_bytes,
           (unsigned long long)g_stats.dma_load_calls);
    printf("DDR Write: %llu bytes (%llu lan DMA)\n",
           (unsigned long long)g_stats.ddr_write_bytes,
           (unsigned long long)g_stats.dma_store_calls);
    printf("MAC ops  : %llu (%.2f MOPS)\n",
           (unsigned long long)g_stats.mac_ops, ops / 1e6);
    printf("Arithmetic Intensity: %.2f OPs/Byte\n", ai);
    printf("Thoi gian toi thieu cho truy cap DDR (tai %.1f GB/s): %.2f us\n",
           peak_ddr_bw_GBs, min_dram_time_us);
    printf("(Tham khao xung nhip PL: %.0f MHz)\n", clock_MHz);
}
```

### Ý nghĩa của Arithmetic Intensity (AI)

$$\text{AI} = \frac{\text{Tổng số phép tính (OPs)}}{\text{Tổng số byte đọc/ghi DDR4 (Bytes)}}$$

- Nếu **AI thấp** (ví dụ < 5–10 OPs/Byte): khối tăng tốc bị **Memory-Bound** (chờ DDR4 đọc dữ liệu lâu hơn thời gian DSP tính toán). Lúc này thêm DSP cũng không nhanh hơn; bạn phải tăng **Tiling** hoặc giữ dữ liệu lâu hơn trên **URAM/BRAM**.
- Nếu **AI cao**: khối tăng tốc chuyển sang **Compute-Bound** (DSP chạy hết công suất). Lúc này tăng số lượng PE/DSP hoặc tăng xung nhịp PL sẽ trực tiếp giảm thời gian chạy.

---

## 3. Mô phỏng DMA Burst Transfer (64-bit / 128-bit)

Trên ZCU104, cổng AXI HP nối từ PL sang PS DDR4 có độ rộng **64-bit (8 byte/beat)** hoặc **128-bit (16 byte/beat)**. Bạn nên mô phỏng hàm `dma_load` theo cụm `BURST_BYTES` (và kiểm tra độ căn lề địa chỉ — *alignment*).

```c
#define AXI_BUS_BYTES 16   // 128-bit AXI HP port (16 phần tử int8 / chu kỳ)

// Giả lập đọc 1 khối liên tiếp (burst) từ DDR4 -> BRAM/URAM
void dma_load_int8(const int8_t *ddr_src, int8_t *onchip_dst, int count_bytes) {
    for (int i = 0; i < count_bytes; i++) {
        onchip_dst[i] = ddr_src[i];
    }
    // Tính tròn lên theo beat AXI (giống chi phí burst thực tế)
    uint64_t aligned = ((uint64_t)count_bytes + AXI_BUS_BYTES - 1)
                       / AXI_BUS_BYTES * AXI_BUS_BYTES;
    g_stats.ddr_read_bytes += aligned;
    g_stats.dma_load_calls += 1;
}

// Giả lập ghi 1 khối liên tiếp (burst) từ BRAM/URAM -> DDR4
void dma_store_int8(const int8_t *onchip_src, int8_t *ddr_dst, int count_bytes) {
    for (int i = 0; i < count_bytes; i++) {
        ddr_dst[i] = onchip_src[i];
    }
    uint64_t aligned = ((uint64_t)count_bytes + AXI_BUS_BYTES - 1)
                       / AXI_BUS_BYTES * AXI_BUS_BYTES;
    g_stats.ddr_write_bytes += aligned;
    g_stats.dma_store_calls += 1;
}
```

---

## 4. Loop Tiling (Chia khối vừa khít BRAM/URAM)

Giả sử bạn cần nhân ma trận lớn $Y = X \cdot W^T$ với $X$ có kích thước $(M, K)$ và $W$ có kích thước $(N, K)$ vượt quá dung lượng BRAM/URAM. Ta chia thành các **tile** kích thước $(T_M, T_K, T_N)$ thỏa mãn ràng buộc phần cứng:

$$\underbrace{T_M \cdot T_K}_{\text{Input BRAM}} + \underbrace{T_N \cdot T_K}_{\text{Weight URAM}} + \underbrace{4 \cdot T_M \cdot T_N}_{\text{Accumulator BRAM (int32)}} \le \text{Ngân sách On-Chip (với Ping-Pong chia đôi)}$$

> **Mẹo kiểm tra dung lượng:** Với ZCU104 có ~1.37 MiB BRAM và ~3.38 MiB URAM, nếu dùng **Double Buffering (×2)**, tổng ngân sách an toàn cho dữ liệu AI thường giữ ở mức **~600 KB BRAM** và **~1.5 MB URAM** mỗi nhánh (chừa dư địa cho FIFO điều khiển, DMA và line buffer).

### Khung code C mô phỏng Tiling: `Load → Compute → Store`

```c
#define TM 16
#define TN 32
#define TK 64

// Bộ đệm tĩnh mô phỏng BRAM và URAM
static int8_t  bram_x[TM * TK];
static int8_t  uram_w[TN * TK];
static int32_t bram_acc[TM * TN];
static int8_t  bram_y[TM * TN];

void tiled_gemm_int8(
    const int8_t  *ddr_x, int M, int K,
    const int8_t  *ddr_w, int N,
    const int32_t *ddr_bias,
    int8_t        *ddr_y,
    int32_t Mult, uint8_t shift
) {
    for (int m0 = 0; m0 < M; m0 += TM) {
        int m_tile = (m0 + TM <= M) ? TM : (M - m0);

        for (int n0 = 0; n0 < N; n0 += TN) {
            int n_tile = (n0 + TN <= N) ? TN : (N - n0);

            // Khởi tạo accumulator bằng bias cho tile (m0, n0)
            for (int mi = 0; mi < m_tile; mi++) {
                for (int ni = 0; ni < n_tile; ni++) {
                    bram_acc[mi * TN + ni] = ddr_bias[n0 + ni];
                }
            }

            // Vòng lặp cộng dồn theo chiều K
            for (int k0 = 0; k0 < K; k0 += TK) {
                int k_tile = (k0 + TK <= K) ? TK : (K - k0);

                // 1. LOAD X tile từ DDR -> BRAM (theo từng hàng)
                for (int mi = 0; mi < m_tile; mi++) {
                    dma_load_int8(&ddr_x[(m0 + mi) * K + k0],
                                  &bram_x[mi * TK], k_tile);
                }

                // 2. LOAD W tile từ DDR -> URAM
                for (int ni = 0; ni < n_tile; ni++) {
                    dma_load_int8(&ddr_w[(n0 + ni) * K + k0],
                                  &uram_w[ni * TK], k_tile);
                }

                // 3. COMPUTE hoàn toàn trên BRAM/URAM (không chạm DDR!)
                for (int mi = 0; mi < m_tile; mi++) {
                    for (int ni = 0; ni < n_tile; ni++) {
                        int32_t sum = bram_acc[mi * TN + ni];
                        for (int ki = 0; ki < k_tile; ki++) {
                            sum += (int32_t)bram_x[mi * TK + ki]
                                 * (int32_t)uram_w[ni * TK + ki];
                            g_stats.mac_ops++;
                        }
                        bram_acc[mi * TN + ni] = sum;
                    }
                }
            }

            // Requantize kết quả tile trên BRAM
            for (int mi = 0; mi < m_tile; mi++) {
                for (int ni = 0; ni < n_tile; ni++) {
                    int64_t p = (int64_t)bram_acc[mi * TN + ni] * Mult;
                    int32_t v = (int32_t)((p + ((int64_t)1 << (shift - 1))) >> shift);
                    if (v > 127) v = 127;
                    if (v < -128) v = -128;
                    bram_y[mi * TN + ni] = (int8_t)v;
                }
            }

            // 4. STORE Y tile từ BRAM -> DDR
            for (int mi = 0; mi < m_tile; mi++) {
                dma_store_int8(&bram_y[mi * TN],
                               &ddr_y[(m0 + mi) * N + n0], n_tile);
            }
        }
    }
}
```

---

## 5. Double Buffering (Ping-Pong Buffer)

Trong code mục 4, vòng lặp `LOAD → COMPUTE` chạy **tuần tự**: khi `dma_load` đang đọc dữ liệu từ DDR4 thì khối tính toán ngồi chơi, và ngược lại.

Để che giấu độ trễ bộ nhớ, trên FPGA người ta nhân đôi buffer thành **2 ngân hàng (`ping = 0`, `pong = 1`)**:

```c
static int8_t bram_x_pp[2][TM * TK];
static int8_t uram_w_pp[2][TN * TK];

// Ví dụ mô phỏng ý tưởng Ping-Pong theo chiều K
int cur = 0;
// Nạp trước tile đầu tiên (k0 = 0) vào buffer 0
load_tile_k(0, bram_x_pp[cur], uram_w_pp[cur]);

for (int k0 = 0; k0 < K; k0 += TK) {
    int next = cur ^ 1;
    // Trên phần cứng thật (và khi dùng #pragma HLS DATAFLOW),
    // 2 tác vụ dưới đây chạy SONG SONG cùng lúc:
    if (k0 + TK < K) {
        load_tile_k(k0 + TK, bram_x_pp[next], uram_w_pp[next]); // Đọc tile kế tiếp
    }
    compute_tile(bram_x_pp[cur], uram_w_pp[cur], bram_acc);     // Tính tile hiện tại
    cur = next;
}
```

Trong C tuần tự, hai lệnh vẫn chạy lần lượt trên CPU, nhưng **cấu trúc phụ thuộc dữ liệu** đã tách sạch để khi đưa sang Vitis HLS (`#pragma HLS DATAFLOW`) hoặc viết FSM trong Verilog, phần cứng có thể chồng lấp thời gian hoàn toàn:

$$\text{Thời gian 1 bước} \approx \max(\text{Thời gian Load}, \text{Thời gian Compute})$$

thay vì cộng dồn $(\text{Thời gian Load} + \text{Thời gian Compute})$.

---

## 6. Checklist hoàn thành Phần 2

- [ ] Đã kiểm tra kích thước mảng tĩnh `bram_*` và `uram_*` nhỏ hơn giới hạn thật của `XCZU7EV` (~1.37 MiB BRAM, ~3.38 MiB URAM).
- [ ] Hàm tính toán lõi (`compute_tile`) **chỉ đọc/ghi** từ buffer on-chip, không truy cập trực tiếp `ddr_*`.
- [ ] Output của `tiled_gemm_int8` khớp 100% (`max_err = 0`) với bản `linear_int8_golden` ở Phần 1.
- [ ] Đã chạy thử nghiệm thay đổi $(T_M, T_N, T_K)$ và quan sát **Arithmetic Intensity** thay đổi như thế nào.
