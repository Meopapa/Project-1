# Phần 1: Từ mô hình Quantize (Python) sang C Golden Model (Fixed-Point & Bit-Exact)

Mục tiêu của bước này là biến mô hình đã lượng tử hóa (INT8/INT16) từ PyTorch/NumPy thành một chương trình C thuần **không dùng số thực (`float`)**, cho kết quả khớp tuyệt đối (bit-exact) hoặc nằm trong sai số cho phép rất nhỏ so với Python. File C này sẽ làm **chuẩn đối chiếu (Golden Reference)** cho mọi bước tối ưu bộ nhớ và thiết kế phần cứng sau này.

---

## 1. Nguyên tắc viết code C theo tư duy phần cứng

Khi code phần mềm thông thường, ta quen dùng `float`, `malloc`, và vòng lặp linh hoạt. Khi mô phỏng phần cứng FPGA, bạn cần tuân thủ 4 quy tắc:

| Quy tắc | Nên dùng | Nên tránh | Lý do phần cứng |
| :--- | :--- | :--- | :--- |
| **Kiểu dữ liệu rõ độ rộng bit** | `int8_t`, `uint8_t`, `int16_t`, `int32_t`, `int64_t` (`<stdint.h>`) | `int`, `long`, `float`, `double` | Mỗi dây dữ liệu (wire) và thanh ghi (register) trên FPGA có độ rộng bit cố định; `float` tốn nhiều LUT/DSP hơn rất nhiều so với số nguyên. |
| **Quản lý bộ nhớ tĩnh** | Mảng tĩnh toàn cục hoặc khai báo kích thước hằng (`static int8_t buf[N]`) | `malloc()`, `calloc()`, `free()`, đệ quy | FPGA không có hệ điều hành/heap ở tầng PL; bộ nhớ BRAM/URAM phải biết trước kích thước khi tổng hợp. |
| **Vòng lặp có biên cố định** | `for (int i = 0; i < K; i++)` với `K` là hằng số hoặc tham số bị chặn trên | `while` không rõ số lần lặp | Giúp bộ tổng hợp (HLS) ước lượng độ trễ và pipeline chính xác. |
| **Tách rõ dữ liệu vào/ra** | Hàm lõi chỉ nhận con trỏ mảng input, weight, bias, output | Gọi `printf()` hay `fopen()` bên trong hàm lõi | Hàm lõi (`kernel`) sẽ trở thành khối IP phần cứng; `printf`/`fopen` chỉ nằm trong hàm `main()` (testbench). |

---

## 2. Xuất dữ liệu đã Quantize từ Python

Trước khi viết C, bạn cần xuất 4 thành phần từ mô hình Python đã quantize (giả sử lượng tử hóa đối xứng per-tensor hoặc per-channel):

1. **Trọng số (`weights.bin`):** đã ép kiểu `np.int8`.
2. **Độ lệch (`bias.bin`):** thường đã quantize sang `np.int32` (vì cộng trực tiếp sau tích lũy `int32`).
3. **Tham số requantize (`scale`):** thay vì nhân `float` trên phần cứng, biểu diễn hệ số tỉ lệ thực $S = \frac{S_{in} \cdot S_w}{S_{out}}$ thành cặp số nguyên $(M, n)$ sao cho:
   $$S \approx \frac{M}{2^n}$$
   trong đó $M$ là số nguyên dương (`int32_t`, thường chuẩn hóa về khoảng $[2^{30}, 2^{31}-1]$ hoặc $[2^{15}, 2^{16}-1]$) và $n$ là số bit dịch phải (`uint8_t`).
4. **Input & Output chuẩn (`input.bin`, `golden_output.bin`):** để testbench C tự động so sánh kết quả từng phần tử.

### Mẹo Python để xuất cặp số nguyên $(M, n)$

```python
import numpy as np

def float_to_fixed_multiplier(scale_float, n_bits=16):
    """Chuyển scale thực (0 < scale < 1) thành (M, shift) sao cho scale ≈ M / 2^shift."""
    shift = 0
    val = scale_float
    max_val = (1 << (n_bits - 1)) - 1
    while val * 2.0 <= max_val and shift < 31:
        val *= 2.0
        shift += 1
    M = int(round(val))
    return M, shift

# Ví dụ lưu mảng ra file nhị phân
# w_int8.astype(np.int8).tofile("weights.bin")
# b_int32.astype(np.int32).tofile("bias.bin")
# x_int8.astype(np.int8).tofile("input.bin")
# y_ref_int8.astype(np.int8).tofile("golden_output.bin")
```

> **Lưu ý về layout bộ nhớ:** Nếu ma trận weight có shape `(OUT_CH, IN_CH)`, hãy xác định trước phần cứng đọc theo hàng (`row-major`) hay theo từng khối (`tile-major`) để đóng gói nhất quán ngay từ script Python.

---

## 3. Công thức số học nguyên cho Requantize

Một phép nhân ma trận / tích chập lượng tử hóa gồm 3 giai đoạn:

1. **Nhân-cộng (MAC):** nhân `int8_t` với `int8_t` tạo tích `int16_t`, cộng dồn vào bộ tích lũy `int32_t` (để không tràn số khi cộng hàng nghìn phần tử).
2. **Cộng bias:** cộng thêm `bias` kiểu `int32_t`.
3. **Requantize (Co giãn + Làm tròn + Bão hòa):** đưa giá trị `int32_t` về lại dải `int8_t` ($[-128, 127]$) bằng nhân `M`, cộng bù làm tròn nửa lên ($2^{n-1}$), dịch phải `n` bit và bão hòa (clip/saturate).

### Code C cho hàm Requantize chuẩn phần cứng

```c
#include <stdint.h>

static inline int8_t clip_int8(int32_t x) {
    if (x > 127)  return 127;
    if (x < -128) return -128;
    return (int8_t)x;
}

static inline int8_t requantize_int32_to_int8(
    int32_t acc,
    int32_t M,
    uint8_t shift,
    int32_t zero_point_out
) {
    // Dùng int64_t ở bước trung gian để tránh tràn 32-bit khi nhân acc * M
    int64_t prod = (int64_t)acc * (int64_t)M;
    int64_t rounding = (shift > 0) ? ((int64_t)1 << (shift - 1)) : 0;
    int32_t scaled = (int32_t)((prod + rounding) >> shift);
    return clip_int8(scaled + zero_point_out);
}
```

> **Cảnh báo:** Trên C thuần, phép dịch phải `>>` trên số âm có dấu (`signed`) là hành vi *implementation-defined* ở chuẩn cũ, dù GCC/Clang trên x86 và ARM đều dùng *arithmetic shift* (giữ nguyên bit dấu). Khi chuyển sang Vitis HLS, `ap_int<N>` đảm bảo chuẩn *arithmetic right shift* chính xác từng bit.

---

## 4. Ví dụ hoàn chỉnh: Golden Model cho lớp Linear (GEMM) INT8

```c
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

#define IN_FEAT   128
#define OUT_FEAT  64

static inline int8_t clip_int8(int32_t x) {
    if (x > 127)  return 127;
    if (x < -128) return -128;
    return (int8_t)x;
}

static inline int8_t requantize(int32_t acc, int32_t M, uint8_t shift, int32_t zp_out) {
    int64_t prod = (int64_t)acc * (int64_t)M;
    int64_t rounding = (shift > 0) ? ((int64_t)1 << (shift - 1)) : 0;
    return clip_int8((int32_t)((prod + rounding) >> shift) + zp_out);
}

// Kernel thuần phần cứng: không dùng float, không dùng malloc
void linear_int8_golden(
    const int8_t  input[IN_FEAT],
    const int8_t  weight[OUT_FEAT][IN_FEAT],
    const int32_t bias[OUT_FEAT],
    int8_t        output[OUT_FEAT],
    int32_t       zp_in,
    int32_t       zp_out,
    int32_t       M,
    uint8_t       shift
) {
    for (int oc = 0; oc < OUT_FEAT; oc++) {
        int32_t acc = bias[oc];
        for (int ic = 0; ic < IN_FEAT; ic++) {
            int32_t x = (int32_t)input[ic] - zp_in;
            int32_t w = (int32_t)weight[oc][ic];
            acc += x * w;
        }
        output[oc] = requantize(acc, M, shift, zp_out);
    }
}

// Hàm kiểm thử tự động trong main() (testbench)
int compare_outputs(const int8_t *actual, const int8_t *golden, int len) {
    int mismatch = 0;
    int max_err = 0;
    for (int i = 0; i < len; i++) {
        int err = abs((int)actual[i] - (int)golden[i]);
        if (err > max_err) max_err = err;
        if (err > 0) mismatch++;
    }
    printf("So phan tu lech: %d/%d | Sai so lon nhat (LSB): %d\n",
           mismatch, len, max_err);
    return mismatch;
}
```

---

## 5. Checklist hoàn thành Phần 1

- [ ] Đã xuất thành công `input.bin`, `weights.bin`, `bias.bin`, `golden_output.bin` từ Python.
- [ ] Hàm lõi (`kernel`) không chứa `float`, `double`, `malloc`, hay `printf`.
- [ ] Biên dịch và chạy bằng `gcc -O2 -Wall -Wextra golden.c -o golden && ./golden` trên Linux không có cảnh báo.
- [ ] Kết quả `actual` khớp `golden` với `max_err = 0` (hoặc `<= 1` LSB nếu Python dùng kiểu làm tròn *round-to-even* khác *round-half-up*).
- [ ] Kiểm tra không có hiện tượng tràn số (`overflow`) ở biến tích lũy `acc` (với `INT8 × INT8` cộng tối đa ~131,000 lần vẫn nằm gọn trong `int32_t`).
