# Phần 4: Cầu nối từ C Mô phỏng sang Vitis HLS & Triển khai trên ZCU104

Khi bộ khung C (Phần 1–3) đã chạy đúng về mặt logic, đo được bộ nhớ/băng thông và khớp Golden Model, bạn có hai con đường lên phần cứng ZCU104: dùng **Vitis HLS** (biên dịch C/C++ thành RTL nhanh) hoặc viết tay **Verilog/SystemVerilog** (dùng file C làm Golden Reference). Phần này tập trung vào luồng **Vitis HLS + AXI** vì nó ngắn nhất và dễ kiểm chứng nhất.

---

## 1. Kiến trúc hệ thống PS ↔ PL trên ZCU104

Trên bo mạch ZCU104, phần cứng hoạt động phối hợp giữa **PS (4 nhân Arm Cortex-A53 chạy Linux/Bare-metal)** và **PL (khối IP tăng tốc FPGA của bạn)** thông qua 12 cổng AXI nội bộ:

| Giao thức AXI | Vai trò | Dùng cho dữ liệu nào |
| :--- | :--- | :--- |
| **AXI4-Lite** | Cổng điều khiển (Slave) | CPU ghi các thanh ghi cấu hình: địa chỉ mảng trên DDR4, kích thước `M, N, K`, cờ `start`, đọc cờ `done`. |
| **AXI4-MM (Master)** | Cổng dữ liệu băng thông cao (nối vào **HP / HPC port**) | Khối IP trên PL tự phát lệnh **burst read/write** trực tiếp vào **2 GB PS DDR4** (thay cho hàm `dma_load` / `dma_store` bạn đã viết ở Phần 2). |
| **AXI4-Stream** | Truyền luồng FIFO không cần địa chỉ | Nối trực tiếp giữa các tầng IP liên tiếp (ví dụ: DMA IP → Conv IP → Requantize IP) để giảm truy cập DDR4 trung gian. |

### Luồng chạy thực tế trên ZCU104

1. Ứng dụng C/Python trên **PS (Cortex-A53)** cấp phát vùng nhớ vật lý liên tiếp trong **PS DDR4** và chép `input`, `weight`, `bias` vào.
2. PS ghi địa chỉ vật lý các mảng này qua **AXI4-Lite** rồi bật bit `ap_start = 1`.
3. Khối **PL Accelerator** tự đọc burst từ DDR4 qua **AXI4-MM**, nạp vào **URAM/BRAM**, chạy mảng PE (`DSP48E2`), requantize, rồi ghi kết quả `output` ngược lại DDR4.
4. PL bật cờ `ap_done = 1` (hoặc bắn ngắt IRQ về PS). PS đọc kết quả từ DDR4 và kiểm chứng.

---

## 2. Chuyển đổi code C mô phỏng sang Vitis HLS C++

Những thay đổi chính từ C chuẩn (`gcc`) sang Vitis HLS (`vitis_hls`):

| Trong C mô phỏng (Phần 1–3) | Trong Vitis HLS C++ | Mục đích |
| :--- | :--- | :--- |
| `int8_t`, `int32_t` | `ap_int<8>`, `ap_int<32>` (từ `<ap_int.h>`) | Định nghĩa chính xác mọi độ rộng bit lẻ (như `ap_int<4>`, `ap_int<24>`, `ap_int<48>`) |
| Tham số con trỏ thường | `#pragma HLS INTERFACE m_axi port=ddr_x bundle=gmem0` | Biến con trỏ mảng thành cổng **AXI4-MM** đọc/ghi burst từ PS DDR4 |
| Tham số điều khiển (`M, N, K`) | `#pragma HLS INTERFACE s_axilite port=return` | Tạo thanh ghi **AXI4-Lite** để Cortex-A53 điều khiển |
| Mảng `bram_x[PE_M][TK]` | `#pragma HLS BIND_STORAGE variable=bram_x type=ram_2p impl=bram` | Ép công cụ ánh xạ đúng vào **BRAM** hoặc **URAM** |
| Chạy mảng PE 1 chu kỳ | `#pragma HLS PIPELINE II=1` + `#pragma HLS ARRAY_PARTITION dim=1 complete` | Đạt tốc độ 1 phép lặp/chu kỳ và đọc song song `PE_M` bank nhớ |
| Ping-Pong buffer | `#pragma HLS DATAFLOW` | Cho phép `load_tile`, `compute_tile`, `store_tile` chạy chồng lấp song song |

### Ví dụ khai báo giao diện `top` trong Vitis HLS

```cpp
#include <ap_int.h>

void accelerator_top(
    const ap_int<8>  *ddr_x,
    const ap_int<8>  *ddr_w,
    const ap_int<32> *ddr_bias,
    ap_int<8>        *ddr_y,
    int M, int N, int K,
    ap_int<32> Mult, ap_uint<8> shift
) {
    #pragma HLS INTERFACE m_axi     port=ddr_x    offset=slave bundle=gmem0 depth=4096
    #pragma HLS INTERFACE m_axi     port=ddr_w    offset=slave bundle=gmem1 depth=4096
    #pragma HLS INTERFACE m_axi     port=ddr_bias offset=slave bundle=gmem0 depth=256
    #pragma HLS INTERFACE m_axi     port=ddr_y    offset=slave bundle=gmem2 depth=4096

    #pragma HLS INTERFACE s_axilite port=M
    #pragma HLS INTERFACE s_axilite port=N
    #pragma HLS INTERFACE s_axilite port=K
    #pragma HLS INTERFACE s_axilite port=Mult
    #pragma HLS INTERFACE s_axilite port=shift
    #pragma HLS INTERFACE s_axilite port=return

    // Gọi hàm tiled_gemm_int8 đã kiểm chứng ở Phần 2 & 3
    // ...
}
```

> **Mẹo băng thông trên ZCU104:** Tách `ddr_x`, `ddr_w`, `ddr_y` ra các `bundle` AXI riêng (`gmem0`, `gmem1`, `gmem2`) để chúng có thể được nối vào các cổng **AXI HP** khác nhau trên PS và đọc/ghi đồng thời không tranh chấp bus.

---

## 3. Quy trình kiểm chứng 4 bước trong Vitis HLS

1. **C Simulation (C Sim):** Chạy lại testbench so sánh với `golden_output.bin`. Nếu sai ở đây thì chưa được phép tổng hợp.
2. **C Synthesis (C Synth):** Kiểm tra báo cáo tài nguyên sau tổng hợp so với thông số thật của `XCZU7EV`:
   - `DSP` ≤ 1,728 (nên giữ an toàn ≤ 80% nếu còn ghép hệ thống).
   - `BRAM_18K` ≤ 624 (tương đương 312 khối 36K).
   - `URAM` ≤ 96.
   - `FF` ≤ 460,800 và `LUT` ≤ 230,400.
   - Kiểm tra **II (Initiation Interval)** của vòng lặp lõi có đạt `II = 1` không, và xem `Estimated Clock` có đạt mục tiêu (ví dụ 3.33 ns cho 300 MHz).
3. **C/RTL Co-Simulation:** HLS tự sinh testbench RTL và chạy mô phỏng chu kỳ chính xác (cycle-accurate) để xác nhận không có lỗi deadlock, lỗi burst AXI hay sai lệch timing.
4. **Export IP → Vivado Block Design:** Kết nối IP vào `Zynq UltraScale+ MPSoC` (bật các cổng `S_AXI_HP0..HP3_FPD`), gán clock, sinh `.bit` + `.xsa`, rồi chạy trên ZCU104 bằng **PetaLinux / Vitis Bare-metal / PYNQ**.

---

## 4. Lộ trình bài tập tự luyện (3 cấp độ)

### Cấp độ 1 — Cơ bản (1–2 ngày)
- Viết C thuần (`gcc`) cho 1 lớp **Linear/GEMM** hoặc **Conv2D** đã quantize INT8.
- Xuất binary từ Python và kiểm chứng `max_err == 0` với Golden Output.

### Cấp độ 2 — Trung bình (3–5 ngày)
- Tách vùng mảng tĩnh `ddr_*`, `bram_*`, `uram_*` trong C.
- Viết `dma_load()`, `dma_store()` có bộ đếm `ddr_read_bytes`, `ddr_write_bytes`, `mac_ops` và in ra **Arithmetic Intensity**.
- Áp dụng **Loop Tiling** với $(T_M, T_N, T_K)$ sao cho vừa khít dung lượng BRAM/URAM của ZCU104, rồi so sánh với kết quả Cấp độ 1.

### Cấp độ 3 — Sẵn sàng lên phần cứng (1–2 tuần)
- Chuyển hàm tính toán thành mảng PE Output Stationary (`PE_M × PE_N`) và cấu trúc **Ping-Pong double buffering**.
- Đưa code sang **Vitis HLS**, thêm `#pragma`, kiểm tra báo cáo `C Synth` (BRAM, URAM, DSP, II, Latency).
- Tối ưu thêm độ rộng port (`ap_int<128>` để đọc 16 phần tử `int8` mỗi chu kỳ) và chạy **Co-Simulation**.

---

## 5. Danh mục tài liệu chính thức nên đọc tiếp

- **AMD/Xilinx UG1267** — *ZCU104 Board User Guide* (sơ đồ bộ nhớ, xung nhịp, cổng kết nối thực tế trên bo mạch).
- **AMD/Xilinx DS891 / DS925** — *Zynq UltraScale+ MPSoC Overview & Switching Characteristics* (tài nguyên chip và Fmax theo speed grade `-2`).
- **AMD/Xilinx UG1399** — *Vitis High-Level Synthesis User Guide* (hướng dẫn `ap_int`, pragma `DATAFLOW`, `PIPELINE`, `ARRAY_PARTITION`, `m_axi`).
- **AMD/Xilinx UG579** — *UltraScale Architecture DSP Slice User Guide* (chi tiết phần cứng `DSP48E2` và cách packing).
- **AMD/Xilinx UG573** — *UltraScale Architecture Memory Resources User Guide* (chi tiết phần cứng `BRAM`, `URAM`, ECC và cascade).
- **Sách tham khảo miễn phí:** *Parallel Programming for FPGAs* (Kastner, Matai, Neuendorffer) — giáo trình rất tốt về HLS, Tiling, Buffering và Systolic Array.
