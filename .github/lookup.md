Để tích hợp **Params** và **FLOPs** vào hàm mục tiêu (Loss Function) nhằm dựng Pareto Front trong Differentiable / Single-Path NAS, phương pháp chuẩn mực và hiệu quả nhất mà các nghiên cứu tiên tiến sử dụng chính là **kết hợp Lookup Table (LUT) với Kỳ vọng Vi phân (Analytical Expected Cost)**.

---

### 1. Xây dựng \\(L_{param}\\) và \\(L_{flop}\\) bằng Lookup Table (LUT) thế nào?

Trong Differentiable / Single-Path NAS, bạn **không cần** phải tính lại dung lượng mô hình trực tiếp qua PyTorch tensor ở mỗi forward pass (vì vừa tốn time vừa khó tính gradient trực tiếp cho \\(\alpha\\)). Thay vào đó, bạn làm theo **2 bước**:

#### Bước 1: Tính trước và lưu vào Lookup Table (Offline Profiling)
Mỗi candidate operator \\(o_j\\) (ví dụ: Conv 3x3, MBConv, CASA, MSLA, VSS/Mamba...) tại tầng \\(l\\) có kích thước Input/Output cố định. Bạn tính sẵn dung lượng của nó:
* \\(P(l, o_j)\\): Số lượng tham số (Params) của operator \\(o_j\\) tại tầng \\(l\\).
* \\(F(l, o_j)\\): Số phép tính số thực (FLOPs) của operator \\(o_j\\) tại tầng \\(l\\).

Lưu các giá trị này vào 2 ma trận/dictionary cố định (Lookup Table):
`LUT_Params[l][j]` và `LUT_Flops[l][j]`.

#### Bước 2: Tính kỳ vọng vi phân (Expected Cost) ở bước Forward
Giả sử tại tầng \\(l\\), xác suất chọn operator \\(o_j\\) dựa trên tham số kiến trúc \\(\alpha_l\\) là \\(p_{l, j}\\) (qua hàm Softmax hoặc Gumbel-Softmax):
\\[p_{l, j} = \frac{\exp(\alpha_{l, j})}{\sum_{k} \exp(\alpha_{l, k})}\\]

Kỳ vọng số Params và FLOPs của toàn bộ SuperNet được tính bằng tổng có trọng số:
\\[\text{Expected\_Params}(\alpha) = \sum_{l \in \text{Layers}} \sum_{j \in \text{Candidates}} p_{l, j} \cdot \text{LUT\_Params}[l][j]\\]
\\[\text{Expected\_FLOPs}(\alpha) = \sum_{l \in \text{Layers}} \sum_{j \in \text{Candidates}} p_{l, j} \cdot \text{LUT\_Flops}[l][j]\\]

> **Vì \\(p_{l, j}\\) chứa tham số \\(\alpha\\), nên \\(\text{Expected\_Params}\\) và \\(\text{Expected\_FLOPs}\\) là các hàm khả vi (differentiable) theo \\(\alpha\\).** Khi tính Loss, gradient có thể lan truyền ngược trực tiếp về \\(\alpha\\) để triệt tiêu các operator quá nặng!

---

### 2. Các dạng công thức \\(L_{param}\\) và \\(L_{flop}\\) phổ biến

Sau khi có \\(\text{Expected\_Params}\\) và \\(\text{Expected\_FLOPs}\\), bạn chuyển thành dạng Loss theo 1 trong 3 cách sau:

#### Dạng A: Target Penalty Loss (Khuyên dùng nếu có ngân sách phần cứng cố định)
Nếu bạn muốn mô hình nằm trong khoảng ngân sách (ví dụ: \\(T_{\text{param}} = 20\text{M}\\), \\(T_{\text{flop}} = 15\text{GFLOPs}\\)):
\\[L_{param} = \max\left(0, \frac{\text{Expected\_Params}}{T_{\text{param}}} - 1\right)^2\\]
\\[L_{flop} = \max\left(0, \frac{\text{Expected\_FLOPs}}{T_{\text{flop}}} - 1\right)^2\\]
* **Cơ chế:** Khi mô hình nhẹ hơn \\(T\\), Loss bằng \\(0\\) (không phạt). Ngay khi vượt quá \\(T\\), Loss tăng theo bình phương để ép mô hình chọn operator nhẹ hơn.

#### Dạng B: Logarithmic Penalty Loss (Dùng khi tìm kiếm Pareto tự do)
\\[L_{param} = \log(\text{Expected\_Params})\\]
\\[L_{flop} = \log(\text{Expected\_FLOPs})\\]
* **Cơ chế:** Hàm Log giúp làm mượt gradient khi Params/FLOPs của mô hình ban đầu quá lớn, tránh tình trạng gradient bị bùng nổ (exploding gradient).

#### Dạng C: Normalized Ratio Loss
\\[L_{param} = \frac{\text{Expected\_Params}}{\text{Baseline\_Params}}\\]
\\[L_{flop} = \frac{\text{Expected\_FLOPs}}{\text{Baseline\_FLOPs}}\\]
*(Trong đó \\(\text{Baseline\_Params}\\) là dung lượng khi chọn toàn bộ operator lớn nhất).*

---

### 3. Phương pháp cân bằng các thành phần Loss (\\(L_{dice}\\), \\(L_{param}\\), \\(L_{flop}\\), \\(L_{decision}\\))

Để kết hợp \\(L_{total} = L_{dice} + \lambda_p \cdot L_{param} + \lambda_f \cdot L_{flop} + \lambda_d \cdot L_{decision}\\) mà không bị ép chết độ chính xác (\\(L_{dice}\\)), bạn nên áp dụng 3 kỹ thuật sau:

1. **Chuẩn hóa quy mô (Magnitude Scale Alignment):**
   * \\(L_{dice}\\) nằm trong khoảng \\(\\).
   * Cần dùng dạng **Target Penalty** hoặc **Normalized Ratio** để \\(L_{param}\\) và \\(L_{flop}\\) cũng dao động trong khoảng \\(\\).
   * Chọn khởi tạo hệ số \\(\lambda_p, \lambda_f \in [0.1, 0.5]\\) để penalty không lấn át \\(L_{dice}\\).

2. **Giai đoạn khởi động trễ (Hardware Penalty Warmup):**
   * **Epoch 1 - 10:** Cho \\(\lambda_p = 0, \lambda_f = 0\\). Mục tiêu là để SuperNet học cách phân đoạn cơ bản (\\(L_{dice}\\)) và ổn định trọng số \\(\alpha\\).
   * **Epoch 11 - 30:** Tăng dần \\(\lambda_p, \lambda_f\\) theo dạng Cosine/Linear Ramp-up từ \\(0 \rightarrow \lambda_{\text{target}}\\). Việc này tránh trường hợp ở các epoch đầu NAS đã vội vàng loại bỏ các Transformer Block hay Operator mạnh chỉ vì chúng nặng.

3. **Dựng Pareto Front bằng cách quét Hệ số (Scalarization Sweep):**
   * Để xây dựng đường cong Pareto Front hoàn chỉnh (trục \\(X\\): Params/FLOPs, trục \\(Y\\): Dice score), bạn thực hiện nhiều lượt search độc lập (hoặc lấy mẫu đa điểm) bằng cách thay đổi tỉ lệ \\(\frac{\lambda_p}{\lambda_f}\\):
     * Lượt 1 (Ưu tiên Dice): \\(\lambda_p = 0.05, \lambda_f = 0.05\\)
     * Lượt 2 (Cân bằng): \\(\lambda_p = 0.2, \lambda_f = 0.2\\)
     * Lượt 3 (Ưu tiên mỏng nhẹ): \\(\lambda_p = 0.5, \lambda_f = 0.5\\)
   * Tập hợp các sub-network tối ưu ở mỗi lượt sẽ tạo thành đường biên **Pareto Front**.

---

💡 *Bạn có muốn xem đoạn code mẫu PyTorch minh họa cách dựng Lookup Table và hàm Loss vi phân \\(\text{Expected\_Params}\\) / \\(\text{Expected\_FLOPs}\\) này không?*