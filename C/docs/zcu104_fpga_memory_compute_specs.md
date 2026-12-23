# Tài nguyên Bộ nhớ và Tính toán FPGA trên AMD/Xilinx ZCU104

Tài liệu này tổng hợp chi tiết thông số phần cứng, kiến trúc tính toán (PS/PL/Hard IP) và hệ thống bộ nhớ (on-chip và off-chip) của bộ kit đánh giá **AMD/Xilinx Zynq UltraScale+ MPSoC ZCU104**, sử dụng chip **XCZU7EV-2FFVC1156**.

---

## 1. Tổng quan thiết bị

| Thông số | Giá trị |
| :--- | :--- |
| **Tên bo mạch** | AMD/Xilinx ZCU104 Evaluation Kit |
| **Mã chip (SoC/FPGA)** | `XCZU7EV-2FFVC1156` (Zynq UltraScale+ MPSoC, dòng EV) |
| **Tiến trình công nghệ** | 16 nm FinFET+ |
| **Speed grade** | `-2` (hiệu năng trung bình–cao trong dải `-1` / `-2` / `-3`) |
| **Đóng gói (Package)** | FFVC1156 (1156-ball FCBGA, kích thước 35 mm × 35 mm) |
| **Kích thước bo mạch** | 14.98 cm × 17.91 cm (5.90 in × 7.05 in) |
| **Nhiệt độ hoạt động bo mạch** | 0 °C đến +45 °C (lưu trữ: -25 °C đến +60 °C) |
| **Tài liệu gốc** | [UG1267](https://www.mouser.com/datasheet/2/903/ug1267-zcu104-eval-bd-1596428.pdf), [DS891](https://docs.amd.com/api/khub/documents/sbPbXcMUiRSJ2O5STvuGNQ/content), [DS925](https://www.farnell.com/datasheets/2301216.pdf) |

---

## 2. Tài nguyên Tính toán (Compute Resources)

### 2.1. Khối Logic Lập trình được (PL — FPGA Fabric)

Phần PL của `XCZU7EV` cung cấp tài nguyên logic và DSP lớn trong phân khúc tầm trung của họ Zynq UltraScale+, phù hợp cho tăng tốc AI biên (edge AI), xử lý ảnh/video và truyền thông tốc độ cao.

| Tài nguyên PL | Số lượng | Chi tiết kiến trúc |
| :--- | :---: | :--- |
| **System Logic Cells** | **504,000** | 504K đơn vị logic hệ thống (tính quy đổi theo AMD/Xilinx) |
| **CLB LUTs** | **230,400** | LUT 6 ngõ vào (6-input LUT); một phần dùng làm Distributed RAM (LUTRAM) hoặc Shift Register |
| **CLB Flip-Flops (FF)** | **460,800** | Thanh ghi đồng bộ (tỉ lệ 2 FF trên mỗi LUT) |
| **DSP48E2 Slices** | **1,728** | Mỗi slice gồm bộ nhân 27×18 bit (có dấu), pre-adder 27 bit và bộ cộng/tích lũy (accumulator) 48 bit |

#### Ước tính năng lực tính toán lý thuyết của DSP48E2

Với kiến trúc **DSP48E2** trên UltraScale+, có thể đóng gói (pack) **2 phép nhân-cộng (MAC) INT8** song song trong 1 slice DSP nhờ bộ nhân 27×18 bit (tức **2 MAC/slice/chu kỳ = 4 OPS/slice/chu kỳ**). Với tổng **1,728 DSP slices**, năng lực đỉnh lý thuyết toàn chip (không tính giới hạn băng thông bộ nhớ và hao phí logic điều khiển) là:

| Xung nhịp PL giả định | INT8 MAC/s (2 MAC/DSP) | Đỉnh lý thuyết INT8 (TOPS) | Ghi chú thực tế |
| :---: | :---: | :---: | :--- |
| **250 MHz** | 864 G MAC/s | **1.73 TOPS** | Dễ đạt timing khi chiếm dụng >70% tài nguyên |
| **300 MHz** | 1,037 G MAC/s | **2.07 TOPS** | Mức xung nhịp tham chiếu phổ biến cho DPU/CNN |
| **400 MHz** | 1,382 G MAC/s | **2.76 TOPS** | Cần pipeline chặt và tối ưu routing |
| **500 MHz** | 1,728 G MAC/s | **3.46 TOPS** | Gần ngưỡng tối đa thực tế cho khối nhân phức tạp |

> **Lưu ý:** Trong các thiết kế thực tế như **DPUCZDX8G** (Vitis AI), một phần tài nguyên DSP/LUT/BRAM được dành cho logic điều khiển, giao tiếp AXI và các khối ngoại vi nên hiệu năng đạt được thường thấp hơn con số đỉnh lý thuyết nêu trên.

### 2.2. Hệ thống Xử lý (PS — Processing System)

| Khối xử lý | Cấu hình nhân | Kiến trúc / Tính năng chính | Xung nhịp tối đa (dòng họ ZU7EV) |
| :--- | :--- | :--- | :---: |
| **APU (Application Processing Unit)** | **Quad-core Arm Cortex-A53** | 64-bit Armv8-A (hỗ trợ A64/A32/T32), NEON Advanced SIMD, FPU single/double precision, CoreSight, ETM, ACP/ACE cache coherency | Lên đến **1.5 GHz** |
| **RPU (Real-Time Processing Unit)** | **Dual-core Arm Cortex-R5F** | 32-bit Armv7-R (A32/T32), FPU single/double precision, hỗ trợ chế độ chạy độc lập hoặc **lockstep** an toàn | Lên đến **600 MHz** |
| **GPU (Graphics Processing Unit)** | **Arm Mali-400 MP2** | 1 Geometry Processor, 2 Pixel Processors; hỗ trợ OpenGL ES 1.1/2.0 và OpenVG 1.1 | Lên đến **667 MHz** |

*Hiệu năng lý thuyết của GPU Mali-400 MP2 (theo DS891): tốc độ điền điểm ảnh 2 Mpixels/s/MHz (~1.33 Gpixels/s ở 667 MHz) và tốc độ tam giác 0.11 Mtriangles/s/MHz (~73 Mtriangles/s ở 667 MHz).*

### 2.3. Khối phần cứng chuyên dụng (Hard IP)

| Khối Hard IP | Số lượng | Khả năng |
| :--- | :---: | :--- |
| **Video Codec Unit (VCU)** | **1** | Mã hóa/giải mã phần cứng chuẩn **H.264 / H.265 (HEVC)**; tổng thông lượng lên đến **4Kp60** (tối đa 32 luồng đồng thời) |
| **AMS (System Monitor)** | **1** | Giám sát nhiệt độ và điện áp nội bộ, ADC 10-bit, tốc độ 1 MSPS |
| **Khối bảo mật** | Tích hợp | Hỗ trợ tăng tốc mật mã RSA, AES, SHA; nguồn pin dự phòng `PSBATT` cho RAM/RTC |

---

## 3. Tài nguyên Bộ nhớ (Memory Resources)

### 3.1. Bộ nhớ On-Chip trên PL (FPGA Fabric)

`XCZU7EV` sở hữu cả **Block RAM (BRAM)** và **UltraRAM (URAM)** dung lượng cao, rất thuận lợi để lưu trọng số (weights), feature maps trung gian và bộ đệm khung hình video mà không phải truy cập DDR4 liên tục.

| Loại bộ nhớ PL | Số khối | Dung lượng mỗi khối | Tổng dung lượng (bit) | Tổng dung lượng (Byte) | Đặc điểm chính |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Distributed RAM (LUTRAM)** | (Từ LUT) | — | **~6.2 Mb** | ~775 KB | Trích từ SLICEM LUTs; độ trễ cực thấp (1 chu kỳ), phù hợp FIFO/buffer rất nhỏ |
| **Block RAM (BRAM)** | **312** | 36 Kb (hoặc 2 × 18 Kb) | **11,232 Kb (~11 Mb)** | **1,404 KB (~1.37 MiB)** | True dual-port, hỗ trợ FIFO cứng và ECC; có thể khởi tạo giá trị từ bitstream |
| **UltraRAM (URAM)** | **96** | 288 Kb | **27,648 Kb (~27 Mb)** | **3,456 KB (~3.38 MiB)** | Dual-port đồng bộ mật độ cao, hỗ trợ ECC, ghép tầng (cascade) linh hoạt; **không** khởi tạo dữ liệu từ bitstream |
| **Tổng BRAM + URAM** | **408** | — | **38,880 Kb (~38 Mb)** | **4,860 KB (~4.75 MiB)** | Con số "38 Mb Memory" trong tài liệu tóm tắt của AMD/Xilinx |
| **Tổng toàn bộ PL On-Chip** | — | — | **~45.1 Mb** | **~5.5 MB** | Cộng cả Distributed RAM, BRAM và URAM |

> *Ghi chú tính toán:* Các dung lượng KB/MB tính theo hệ thập phân ($1\text{ KB} = 1{,}000\text{ B}$), còn MiB theo hệ nhị phân ($1\text{ MiB} = 1{,}048{,}576\text{ B}$). Ví dụ: $312 \times 36\text{ Kb} = 11{,}232\text{ Kb} = 1{,}404\text{ KB} \approx 1.37\text{ MiB}$.

### 3.2. Bộ nhớ On-Chip trên PS (Cache & RAM nội bộ)

| Bộ nhớ PS | Dung lượng | Phạm vi / Tính năng |
| :--- | :---: | :--- |
| **OCM (On-Chip Memory)** | **256 KB** | RAM nội bộ tốc độ cao dùng chung, có hỗ trợ **ECC** |
| **Cortex-A53 L1 I-Cache** | 32 KB / nhân | Tổng 128 KB cho 4 nhân (có bảo vệ chẵn lẻ/ECC) |
| **Cortex-A53 L1 D-Cache** | 32 KB / nhân | Tổng 128 KB cho 4 nhân (có ECC) |
| **Cortex-A53 L2 Cache** | **1 MB** | 16-way set-associative dùng chung cho 4 nhân, có **ECC** |
| **Cortex-R5F L1 I/D-Cache** | 32 KB I + 32 KB D / nhân | Riêng cho từng nhân real-time |
| **Cortex-R5F TCM** | **128 KB / nhân** | Tightly Coupled Memory (tổng 256 KB), độ trễ tất định, có **ECC** |
| **Mali-400 MP2 L2 Cache** | **64 KB** | Bộ nhớ đệm riêng của GPU |

### 3.3. Bộ nhớ Ngoại vi trên Bo mạch ZCU104 (Off-Chip Memory)

| Giao diện bộ nhớ | Dung lượng | Độ rộng bus / Tốc độ | Chi tiết linh kiện & Lưu ý quan trọng |
| :--- | :---: | :---: | :--- |
| **PS-Side DDR4 (hàn sẵn)** | **2 GB** | **64-bit**, DDR4-2400 (tối đa **19.2 GB/s**) | Nối vào bộ điều khiển cứng DDRC bank 504. Gồm **4 chip** Micron `MT40A256M16GE-083E` (4 Gb / 256 Mb × 16, 1.2 V). Theo [AMD Answer Record 73343](https://adaptivesupport.amd.com/s/article/73343), một số bản rev mới dùng chip tương đương `MT40A256M16LY-062E:F`. |
| **PL-Side DDR4 SODIMM (khe J1)** | **Không gắn sẵn** (tùy người dùng lắp) | **64-bit**, tối đa **2400 MT/s** (**19.2 GB/s**); preset mặc định **2133 MT/s** (**17.07 GB/s**) | Nối vào PL banks **64, 65, 66**. **ZCU104 xuất xưởng không có thanh SODIMM.** Khe cắm được thử nghiệm với Micron `MTA8ATF51264HZ-2G6` (PC4-2666, hiện đã ngừng sản xuất), nhưng theo DS925 tốc độ tối đa của giao diện PL trên ZCU104 là 2400 MT/s (chạy qua MIG preset mặc định là 2133 MT/s). |
| **Quad-SPI Flash** | **64 MB** (512 Mbit) | Quad-SPI (PS MIO 0–5) | Micron `MT25QU512ABB8ESF-0SIT`, dùng lưu bitstream/bootloader/cấu hình. |
| **microSD Card Slot** | Tùy thẻ nhớ | SD 3.0 / SDIO | Hỗ trợ boot và chứa hệ điều hành Linux (PetaLinux, Ubuntu). |
| **EEPROM** | Dung lượng nhỏ | I2C | Lưu thông tin quản lý bo mạch (IPMI) và địa chỉ MAC Ethernet. |
| **M.2 SATA (mở rộng)** | Tùy ổ SSD | SATA 3.1 (lên đến 6.0 Gb/s) | Dùng 1 làn PS-GTR để gắn SSD ngoài. |

> **Đính chính phổ biến về PS DDR4:** Một số tờ rơi/brochure đời đầu trên mạng ghi ZCU104 có *"PS DDR4 4GB"*, nhưng tài liệu hướng dẫn chính thức **UG1267 (Mục PS-Side: DDR4 Component Memory)** xác nhận bo mạch sử dụng 4 chip $4\text{ Gb}$ ($256\text{ Mb} \times 16$), tức tổng dung lượng chính xác là **2 GB** ($4 \times 512\text{ MB}$).

---

## 4. Băng thông Liên kết & Mở rộng I/O ảnh hưởng đến Tính toán

Ngoài dung lượng RAM và số lượng DSP/LUT, hiệu năng thực tế của bộ tăng tốc FPGA còn phụ thuộc mạnh vào băng thông truyền dữ liệu giữa PS, PL và thiết bị ngoại vi.

| Giao diện / Tài nguyên | Thông số | Ứng dụng trên ZCU104 |
| :--- | :--- | :--- |
| **Giao tiếp nội bộ PS–PL** | **12 cổng AXI** (32 / 64 / 128-bit) | Kết nối DMA, IP accelerator với bộ nhớ PS DDR4 và bus điều khiển thanh ghi (AXI-Lite) |
| **PS-GTR Transceivers** | **4 làn** (tối đa **6.0 Gb/s**/làn) | Gắn với USB 3.0, DisplayPort 1.2a (2 làn), SATA 3.1 (1 làn) |
| **PL GTH Transceivers** | **20 làn** (tối đa **16.3 Gb/s**/làn) | Trên ZCU104 có **4/20 làn** được đưa ra (gồm 3 làn cho HDMI 2.0 input/output) |
| **HP I/O Banks** | **6 banks** (tổng **312 chân**) | I/O hiệu năng cao (điện áp 1.0 V – 1.8 V), gồm cả PL DDR4 và FMC LPC |
| **MIO Banks** | **3 banks** (tổng **78 chân**) | Ngoại vi cố định phía PS (QSPI, Ethernet GEM3, UART, I2C, SPI, SD) |

---

## 5. Tóm tắt đánh giá cho các bài toán điển hình

- **Deep Learning / Edge AI (DPU / CNN):** Với 1,728 DSP, ~38 Mb BRAM+URAM và 2 GB PS DDR4, ZCU104 là nền tảng tiêu chuẩn để chạy 1 hoặc 2 nhân DPU B4096 (tối ưu tốt với lượng tử hóa INT8). Nếu xử lý batch lớn hoặc mô hình cần nhiều bộ đệm ngoài, nên lắp thêm thanh **PL DDR4 SODIMM** vào khe J1 để tách biệt băng thông đọc/ghi giữa CPU (PS) và bộ tăng tốc (PL).
- **Thị giác máy tính & Video 4K:** Kết hợp VCU cứng (H.264/H.265 4Kp60), cổng HDMI 2.0 in/out và 27 Mb URAM cho phép xây dựng pipeline xử lý ảnh/video độ trễ thấp với ít tải lên CPU.
- **Hệ thống thời gian thực (Heterogeneous):** Có thể phân chia rõ ràng: Linux + điều phối mạng/giao diện trên 4 nhân Cortex-A53, tác vụ điều khiển tất định trên 2 nhân Cortex-R5F (dùng 256 KB TCM riêng), và thuật toán song song nặng trên PL.

---

## 6. Nguồn tham khảo

- AMD/Xilinx — *ZCU104 Board User Guide (UG1267)*: https://www.mouser.com/datasheet/2/903/ug1267-zcu104-eval-bd-1596428.pdf
- AMD/Xilinx — *Zynq UltraScale+ MPSoC Data Sheet: Overview (DS891)*: https://docs.amd.com/api/khub/documents/sbPbXcMUiRSJ2O5STvuGNQ/content
- AMD/Xilinx — *Zynq UltraScale+ MPSoC Data Sheet: DC and AC Switching Characteristics (DS925)*: https://www.farnell.com/datasheets/2301216.pdf
- AMD Adaptive Support — *Answer Record 73343 (Micron PDN DDR4 part change on Evaluation Kits)*: https://adaptivesupport.amd.com/s/article/73343
- AMD Adaptive Support — *ZCU104 PL DDR4 SODIMM Qualification Note*: https://adaptivesupport.amd.com/s/question/0D52E00006hphKbSAI/re-zcu104-sodimm?language=en_US
- XJTAG — *AMD ZCU104 Testing & Flash Programming*: https://www.xjtag.com/development-evaluation-boards/amd-zynq-ultrascale-mpsoc-zcu104/
