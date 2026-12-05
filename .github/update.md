# Đề Xuất Cải Tiến Search Space CNN và Hàm Tối Ưu Pareto

Tài liệu này tổng hợp chi tiết phương án nâng cấp không gian tìm kiếm kiến trúc (NAS Search Space) và hàm tối ưu đa mục tiêu (Multi-Objective Pareto Optimization) cho mô hình **Hybrid CNN-Transformer (CWIN-UNET / CWin-UNet)**.

---

## 1. Định Hướng Thiết Kế Tổng Thể

1. **Transformer Connection:** Tiếp tục sử dụng **Swin-UNet** cố định (`--transformer_type swin`) với cơ chế search nhị phân ON/OFF và tìm kiếm cấu hình (`d_model`, `n_head`, `d_ff`). Không mở rộng thêm nhánh transformer để tránh bùng nổ tham số và tràn bộ nhớ VRAM.
2. **CNN Search Space:** Loại bỏ các toán tử cồng kềnh hoặc kém hiệu quả; bổ sung các block hiện đại đã được chứng minh hiệu quả cao trong phân đoạn ảnh y tế (**MBConv** và **LFE Block** từ MSLAU-Net).
3. **Hàm tối ưu Pareto:** Mở rộng thành phần độ phức tạp ($f_2$) để phạt cả độ nặng của các CNN ops (thay vì chỉ tính transformer connections), chuyển đổi scalarization sang **Augmented Tchebycheff** và tái cân bằng bộ trọng số.

---

## 2. Chi Tiết Thay Đổi Candidate Pool (CNN Operations)

### 2.1. Phân tích loại bỏ (Pruning)
* ❌ **Loại bỏ `Dynamic_convOPS` (và các biến thể down/up):**
  * Chứa $K=4$ bộ kernel riêng biệt kết hợp cơ chế dynamic weighting $\implies$ số tham số lên tới $\approx 36 C^2$ (gấp gần 4 lần Conv 3×3 thông thường và gấp 4–9 lần MBConv/LFE).
  * Làm tăng đáng kể thời gian forward/backward trong quá trình search mà hiệu quả phân đoạn không vượt trội.
* ❌ **Loại bỏ `shuffle_conv`:**
  * Shuffle operation dạng Group Conv không mang lại cải thiện rõ rệt trong trích xuất đặc trưng ranh giới tổn thương y tế; code hiện tại còn tồn dư log in terminal gây chậm.
* ❌ **Loại bỏ `avg_pool` ở Down Cell:**
  * Giữ lại `max_pool` là đủ cho cơ chế downsampling không tham số, vì `max_pool` giữ ranh giới tổn thương tốt hơn so với làm mờ của `avg_pool`.

### 2.2. Phân tích bổ sung (New Blocks)
* ➕ **Bổ sung `MBConv` (Mobile Inverted Bottleneck Conv):**
  * Cấu trúc: `Conv 1x1 (expand)` $\to$ `DWConv 3x3` $\to$ `Conv 1x1 (project linear)`.
  * Tham số chỉ $\approx 4 C^2$ (với $e=2$) hoặc $\approx 8 C^2$ (với $e=4$). Rất mỏng nhẹ, tối ưu gradient cực tốt cho mạng phân đoạn.
* ➕ **Bổ sung `LFE Block` (Local Feature Extraction từ MSLAU-Net):**
  * Cấu trúc:
    1. `pos_embed`: Depthwise Conv 3×3.
    2. Local Feature Attn: `BN -> Conv 1x1 -> DWConv 5x5 -> Conv 1x1` (+ residual).
    3. Convolutional FFN (`CMlp`): `BN -> Conv 1x1 (exp 2x/4x) -> GELU -> Conv 1x1` (+ residual).
  * Receptive field lớn (5×5) kết hợp FFN giúp mô hình bắt chi tiết ranh giới polyp/tổn thương rất tốt với tham số hợp lý ($\approx 6 C^2$ với $e=2$).

### 2.3. Bảng so sánh Candidate Pool Trước và Sau Cập Nhật

| Loại Cell | Candidate Pool Cũ (Số lượng) | Candidate Pool Đề Xuất Mới (Số lượng) | Thay Đổi Cụ Thể |
|---|---|---|---|
| **Normal Cell** | `none`, `Dynamic_convOPS`, `identity`, `cweight`, `dil_conv`, `dep_conv`, `shuffle_conv`, `conv` **(8 ops)** | `none`, `identity`, `cweight`, `dil_conv`, `dep_conv`, `conv`, **`mbconv`**, **`lfe_block`** **(8 ops)** | ➖ Bỏ: `Dynamic_convOPS`, `shuffle_conv`<br>➕ Thêm: `mbconv`, `lfe_block` |
| **Down Cell** | `down_Dynamic_convOPS`, `avg_pool`, `max_pool`, `down_cweight`, `down_dil_conv`, `down_dep_conv`, `down_conv` **(7 ops)** | `max_pool`, `down_cweight`, `down_dil_conv`, `down_dep_conv`, `down_conv`, **`down_mbconv`** **(6 ops)** | ➖ Bỏ: `down_Dynamic_convOPS`, `avg_pool`<br>➕ Thêm: `down_mbconv` |
| **Up Cell** | `up_Dynamic_convOPS`, `up_cweight`, `up_dep_conv`, `up_conv`, `up_dil_conv` **(5 ops)** | `up_cweight`, `up_dep_conv`, `up_conv`, `up_dil_conv`, **`up_mbconv`** **(5 ops)** | ➖ Bỏ: `up_Dynamic_convOPS`<br>➕ Thêm: `up_mbconv` |

> [!NOTE]
> Tổng số candidates ở mỗi cell được giữ ở mức **5 – 8 toán tử**. Đây là "sweet spot" của DARTS-based NAS, đảm bảo gradient $\alpha$ không bị phân mảnh/pha loãng khi lấy softmax trên 14 edges.

---

## 3. Kế Hoạch 4 Bước Triển Khai

```mermaid
flowchart TD
    B1["Bước 1: Cập nhật Candidate Pool<br/>(hct_net/operations.py & genotypes.py)"] --> B2["Bước 2: Mở rộng Hàm Mục Tiêu f2<br/>(utils/pareto_optimization.py)"]
    B2 --> B3["Bước 3: Chuyển đổi Scalarization sang Augmented Tchebycheff<br/>(scripts/run_train_cvc.sh)"]
    B3 --> B4["Bước 4: Điều chỉnh Trọng số Pareto<br/>(dice=0.5, complexity=0.35, connection=0.15)"]
```

### Bước 1: Thêm MBConv + LFE vào normal/down/up cell candidate pool
* **Files liên quan:**
  * [`hct_net/operations.py`](file:///data/KHTN2023/KLTN/cwin-unet/hct_net/operations.py)
  * [`hct_net/genotypes.py`](file:///data/KHTN2023/KLTN/cwin-unet/hct_net/genotypes.py)
* **Nội dung thực hiện:**
  1. Định nghĩa class `MBConvOp(BaseOp)` hỗ trợ cả stride=1 (normal), stride=2 (down) và transpose (up).
  2. Định nghĩa class `LFEOp(BaseOp)` chuẩn hóa từ kiến trúc MSLAU-Net (`pos_embed` + `attn 5x5` + `CMlp`).
  3. Đăng ký các key toán tử mới vào dictionary `OPS` trong `operations.py`:
     * `mbconv`, `down_mbconv`, `up_mbconv`
     * `lfe_block`
  4. Cập nhật các danh sách candidate: `CellPos`, `CellLinkDownPos`, `CellLinkUpPos` trong `genotypes.py`.

---

### Bước 2: Mở rộng hàm mục tiêu $f_2$ để tính Expected FLOPs/Complexity của CNN ops
* **File liên quan:**
  * [`utils/pareto_optimization.py`](file:///data/KHTN2023/KLTN/cwin-unet/utils/pareto_optimization.py)
* **Thực trạng:** 
  Hàm `_compute_complexity_objective(model, args)` hiện tại chỉ tính toán chi phí bật/tắt transformer connection và config của transformer. Toàn bộ độ nặng của CNN ops trong các cell đang bị bỏ qua.
* **Nội dung thực hiện:**
  1. Xây dựng bảng chuẩn hóa chi phí tương đối (Relative Complexity Lookup) cho các toán tử CNN:
     $$\text{cost}(none) = 0, \quad \text{cost}(identity) = 0.05, \quad \text{cost}(dep\_conv) = 0.2, \quad \dots, \quad \text{cost}(lfe) = 0.8$$
  2. Tính toán expected CNN complexity theo xác suất softmax của kiến trúc:
     $$C_{\text{CNN}} = \sum_{e=1}^{14} \sum_{op} \text{Softmax}(\alpha_{e, op}) \times \text{cost}(op)$$
  3. Kết hợp vào objective $f_2$:
     $$f_2 = 0.4 \times r_{\text{conn}} + 0.3 \times r_{\text{trans\_comp}} + 0.3 \times r_{\text{cnn\_comp}}$$

---

### Bước 3: Thử nghiệm Augmented Tchebycheff thay Weighted Sum
* **File liên quan:**
  * [`utils/pareto_optimization.py`](file:///data/KHTN2023/KLTN/cwin-unet/utils/pareto_optimization.py#L358-L407)
  * [`scripts/run_train_cvc.sh`](file:///data/KHTN2023/KLTN/cwin-unet/scripts/run_train_cvc.sh)
* **Lý do:**
  Khi mở rộng không gian tìm kiếm CNN, Pareto front thực tế có nhiều vùng không lồi (non-convex). Phương pháp `weighted_sum` tuyến tính thường bỏ sót các nghiệm cân bằng tốt. Hàm `augmented_tchebycheff` đã có sẵn trong `utils/pareto_optimization.py`:
  $$\mathcal{L}_{\text{arch}} = \max_i \{w_i \cdot f_i\} + \rho \sum_{i} f_i \quad (\text{với } \rho = 0.05)$$
* **Nội dung thực hiện:**
  Thêm cờ cấu hình vào lệnh chạy:
  ```bash
  --pareto_scalarization "augmented_tchebycheff"
  ```

---

### Bước 4: Điều chỉnh bộ trọng số Pareto
* **File liên quan:**
  * [`scripts/run_train_cvc.sh`](file:///data/KHTN2023/KLTN/cwin-unet/scripts/run_train_cvc.sh#L84-L86) (hoặc script huấn luyện tương ứng)
* **Cấu hình đề xuất:**
  ```bash
  --pareto_weight_dice 0.5 \
  --pareto_weight_complexity 0.35 \
  --pareto_weight_connection 0.15 \
  --diversity_loss_type "entropy"
  ```
* **Ý nghĩa:**
  * `dice = 0.5`: Chiếm 50% độ ưu tiên để đảm bảo chất lượng phân đoạn segmentation (đặc biệt quan trọng với dataset CVC).
  * `complexity = 0.35`: Tăng tỷ trọng để kiểm soát chặt chẽ cả FLOPs của transformer lẫn các block CNN mới (MBConv/LFE).
  * `connection = 0.15`: Giảm bớt tỷ trọng connection do cấu trúc transformer đã cố định Swin, chỉ cần đủ lực ép ON/OFF dứt khoát bằng entropy loss.
