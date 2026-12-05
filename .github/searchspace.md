### 1. Bổ sung các Operator CNN & Fusion hiện đại vào Candidate Pool

Bạn có thể thay thế hoặc bổ sung các phép cuộn đơn lẻ trong CWIN-UNET bằng các **Block hoàn chỉnh** đã được chứng minh hiệu quả cao từ các bài báo khác:

* **Khối trích xuất chi tiết cục bộ (Lightweight Local Features):**
  * **MBConv (Mobile Inverted Bottleneck)** (*từ MedLiteNet*): Kết hợp Depthwise Separable Conv với hệ số mở rộng kênh (expansion factor), giúp giảm hơn 90% tham số mà vẫn bắt chi tiết vi mô rất tốt.
  * **LFE Block (Local Feature Extraction)** (*từ MSLAU-Net*): Kết hợp DWConv 3x3 (mã hóa vị trí tương đối) + Conv 1x1 + DWConv 5x5 + FFN, trích xuất cấu trúc cục bộ đa tỷ lệ.
* **Khối Attention & Tối ưu ranh giới (Boundary & Channel Attention):**
  * **CASA (Channel-Adaptive Sparse Attention)** (*từ DCF-Net*): Kết hợp Cross-Covariance Attention (XCA) lọc kênh và Top-k Sparse Attention (TKSA) để tự động làm thưa và loại bỏ nhiễu vùng nền.
  * **BAA (Boundary-Aware Attention)** (*từ MedLiteNet*): Sử dụng bộ lọc gradient không gian (như Laplacian) kết hợp Sigmoid để nhân bản và làm nổi bật các đường biên mờ/phức tạp.
* **Khối Skip-Connection & Fusion (Dung hợp Encoder - Decoder):**
  * **SSCF (Synergistic Skip-connection and Cross-layer Fusion)** (*từ DCF-Net*): Dung hợp đặc trưng giữa các tầng qua SCSA và Lite-FFN để xóa khoảng cách ngữ nghĩa.
  * **SDI (Semantics and Detail Infusion)** (*từ A hybrid CNN-Transformer*): Kết hợp CBAM (Channel + Spatial Attention) với căn chỉnh đa tỷ lệ.
  * **XSkip Connection** (*từ CiUNet*): Đưa trực tiếp feature nông từ CNN qua Spatial Attention để hồi phục ranh giới bị mất khi downsampling.

---

### 2. Đưa cụm Transformer/Attention vào Search Space (Searchable Transformer Space)

Thay vì cố định cụm Transformer, bạn thiết kế **Super-Transformer Block** cho phép NAS tự tìm kiếm cả cấu trúc lẫn siêu tham số:

* **Tìm kiếm Kiểu Mechanism (Attention Operator Search):**
  * *W-MSA / SW-MSA* (*từ Swin Transformer): Tính attention theo cửa sổ trượt.
* **Tìm kiếm Siêu tham số (Hyperparameter Search Space):**
  * **Số lượng Head (\\(H\\)):** Tự chọn trong tập Candidate \\(\{2, 4, 8\}\\).
  * **Số lượng stacked layers (\\(L\\)):** Tự chọn \\(\{2, 4, 6\}\\) tùy thuộc vào độ sâu encoder/decoder.

---

### 3. Phương pháp Tìm kiếm Hiệu quả (Efficient Search Strategy)

Khi không gian tìm kiếm mở rộng cả ở nhánh CNN lẫn nhánh Transformer, nguy cơ bị **bùng nổ bộ nhớ GPU (OOM)** và tốn thời gian tìm kiếm là rất cao. Để giải quyết, bạn nên áp dụng chiến lược sau:

1. **Giữ nguyên chiến lược Single-Path với Gumbel-Softmax / One-Hot Encoding (giống CWIN-UNET):**
   * CWIN-UNET tìm kiếm rất nhanh (chỉ tốn 1.78 giờ và 4.85 GB VRAM) nhờ chiến lược **Single-Path Search**. Tại mỗi bước huấn luyện SuperNet, mô hình chỉ lấy mẫu duy nhất **1 sub-network đại diện** dựa trên phân phối xác suất One-Hot encoding. Điều này giữ bộ nhớ GPU ở mức \\(O(1)\\) cố định kể cả khi Search Space mở rộng.
2. **Phân cấp Không gian Tìm kiếm (Hierarchical / Two-Stage Search):**
   * *Stage 1 (Macro Architecture Search):* Quyết định phân bổ tầng nào dùng CNN (LFE/MBConv) và tầng nào dùng Transformer/Mamba (GFE/MSLA). Ví dụ: MSLAU-Net chứng minh việc dùng CNN ở 2 stage đầu và Transformer ở 2 stage sau mang lại hiệu năng cao nhất.
   * *Stage 2 (Micro Operator & Param Search):* Cho NAS tìm các khối chi tiết (CASA, BAA, MBConv) và tham số của cụm Transformer (heads, sampling points, depth).
3. **Multi-Objective Loss (Khềm chế kích thước mô hình):**
   * Thêm thành phần phạt FLOPs/Params vào Loss function trong quá trình tìm kiếm:
     \\[\mathcal{L}_{Search} = \mathcal{L}_{Seg} + \lambda \cdot \log(\text{FLOPs}_{subnet})\\]
   * Định hướng này giúp NAS tự động ưu tiên các khối mỏng nhẹ như **MSLA** (\\(5.05\text{ GFLOPs}\\)) hoặc **MBConv** (\\(3.2\text{M params}\\)) mà vẫn giữ được độ chính xác cao.

### 1. Đánh giá thuật toán Single-Path NAS của CWIN-UNET
* **Ưu điểm lớn nhất:** Thuật toán Single-Path NAS của CWIN-UNET (dựa trên phân phối xác suất One-Hot / DSNAS) cực kỳ tiết kiệm bộ nhớ GPU (chỉ tốn **4.85 GB VRAM**) và thời gian tìm kiếm siêu nhanh (**1.78 giờ**). Nguyên nhân là tại mỗi bước lan truyền tiến/lùi (forward/backward), nó chỉ lấy mẫu duy nhất 1 sub-network đại diện thay vì phải giữ toàn bộ SuperNet trên VRAM.
* **Hạn chế khi Search Space phình to:** Khi bạn đưa thêm nhiều Operator phức tạp (như Mamba, CASA, MBConv, các dạng Transformer Attention khác nhau), thuật toán dựa trên gradient đơn thuần của Single-Path dễ bị **hội tụ cục bộ (local optima)** hoặc xảy ra hiện tượng thiên vị các phép toán quá nhẹ (như Skip Connection) khiến hiệu năng phân đoạn suy giảm.

---

### 2. Các đề xuất nâng cấp thuật toán tìm kiếm (Search Strategy)

#### A. Đưa FLOPs và Params trực tiếp vào Hàm mục tiêu (Multi-Objective Loss)
Để mô hình "vừa nhẹ vừa mạnh", bạn có thể bổ sung các thành phần phạt phần cứng trực tiếp vào quá trình cập nhật kiến trúc \\(\alpha\\):

\\[\mathcal{L}_{Search} = \mathcal{L}_{Seg} + \lambda_1 \cdot \log(\text{FLOPs}_{subnet}) + \lambda_2 \cdot \log(\text{Params}_{subnet})\\]

* Trong đó \\(\mathcal{L}_{Seg}\\) là Dice/Cross-Entropy Loss, còn \\(\lambda_1, \lambda_2\\) là các hệ số điều tiết cân bằng giữa độ chính xác và dung lượng mô hình.
* Nếu muốn tìm kiếm bề mặt Pareto (Pareto Front) tối ưu đồng thời cả độ chính xác lẫn chi phí tính toán, bạn có thể áp dụng công thức tối ưu hóa đa mục tiêu dạng tuyến tính hóa (scalarization) như trong **TransCODE/EdgeTran**.

#### B. Tích hợp Mô hình Đóng thế (Surrogate Model) & Active Learning (*từ HA-ENAS & EdgeTran/TransCODE*)
Khi không gian tìm kiếm trở nên khổng lồ, việc tính toán toàn bộ trên SuperNet sẽ rất tốn kém. Giải pháp là kết hợp **Surrogate Model**:
1. Sử dụng một mô hình đóng thế siêu nhẹ (như GBDT, MLP 6 tầng, hoặc NPN) để dự đoán độ chính xác và FLOPs của hàng nghìn sub-network tiềm năng trong vài giây mà không cần forward qua SuperNet.
2. Thuật toán **Active Learning** sẽ liên tục chọn ra các sub-network có độ bất định (uncertainty) cao để huấn luyện lại (retrain) ngắn hạn trên SuperNet và cập nhật lại bộ dự đoán Surrogate.
3. Phương pháp này (như trong **HA-ENAS**) giúp thuật toán tìm kiếm quét được quy mô giải pháp lớn hơn gấp hàng ngàn lần mà chi phí tính toán tăng không đáng kể.

#### C. Cải tiến quy trình huấn luyện SuperNet với "Sandwich Training Rule" (*từ HA-ENAS*)
Khi Search Space kết hợp cả CNN, Transformer và MLP/Mamba, các trọng số bị chồng chéo (coupled weights) trong SuperNet sẽ làm nhiễu kết quả đánh giá. Để khắc phục, bạn nên áp dụng **Modified Sandwich Training Rule**:
* Trong mỗi batch huấn luyện SuperNet, thay vì chỉ lấy mẫu 1 subnet ngẫu nhiên, ta tiến hành lan truyền tiến (forward) cho \\(N + 3\\) sub-networks:
  * **Subnet lớn nhất** (Full capacity).
  * **Subnet nhỏ nhất** (Smallest capacity).
  * **Các Subnet mỏ neo (Anchor subnets):** Subnet thuần CNN, Subnet thuần Transformer, Subnet thuần MLP.
  * **\\(N\\) Subnets lấy mẫu ngẫu nhiên**.
* Quy trình này đảm bảo các Operator khác biệt về bản chất không bị triệt tiêu lẫn nhau trong quá trình huấn luyện SuperNet.

#### D. Thêm bước Hậu xử lý Tinh chỉnh Cấu trúc "Grow-and-Prune" (*từ GPTran / TransCODE*)
Sau khi Single-Path NAS đã tìm ra sub-network tối ưu nhất, bạn có thể thực hiện thêm một bước **Hậu xử lý cục bộ (Post-processing)** gọi là **GPTran (Grow-and-Prune)**:
* **Prune (Cắt tỉa):** Đánh giá trọng số của các Attention Head hoặc các lớp Feed-Forward (FFN), tự động cắt tỉa các Head/kênh có trọng số trung bình nhỏ nhất.
* **Grow (Mở rộng):** Bổ sung thêm Head hoặc kênh FFN tại những tầng có gradient lớn nhất để bù đắp dung lượng.
* Quy trình lặp Grow-and-Prune này giúp ép FLOPs/Params xuống mức tối đa mà độ chính xác (Dice score) không bị sụt giảm.

---

### Tóm tắt luồng thiết kế đề xuất cho bạn
1. **Khởi tạo & Train SuperNet:** Dùng **Sandwich Training Rule**.
2. **Search Loop:** Dùng **Single-Path NAS** kết hợp **Multi-Objective Loss (FLOPs/Params penalty)** + **Surrogate Model** hỗ trợ dự đoán nhanh.
3. **Hậu xử lý:** Áp dụng **Block-level Grow-and-Prune** để tối ưu hóa lần cuối số lượng Head và kênh FFN.
