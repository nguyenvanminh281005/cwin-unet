# Chiến lược tìm kiếm kiến trúc hiện tại

Tài liệu này tóm tắt quy trình search đang được chạy bởi `scripts/run_train.sh` và `hct_net/train.py`.

## Cấu hình chạy chính

Script `scripts/run_train.sh` chạy search với các tham số quan trọng sau:

| Thành phần | Giá trị hiện tại |
|---|---:|
| Dataset | `cvc` |
| Model | `UnetLayer7` |
| Số layer | `7` |
| Transformer | `swin` |
| Window size | `7` |
| Số encoder layer trong mỗi transformer block | `4` |
| Tổng epoch search | `60` |
| Bắt đầu update architecture | sau epoch `30` |
| Batch train / val | `2 / 2` |
| Loss segmentation | `bcedice` |
| Optimizer weight | SGD, `lr = 0.025`, `weight_decay = 5e-4` |
| Optimizer architecture | Adam, `arch_lr = 3e-4` |
| Gradient clipping | `5` |
| Gumbel temperature | từ `1.0`, anneal về tối thiểu `0.3` |
| Pareto weights | Dice `0.5`, Complexity `0.25`, Entropy/connection `0.25` |

Với `layers = 7`, số vị trí transformer connection được search là:

\[
N_{trans} = \frac{layers - 1}{2} = 3
\]

Tức là search có 3 vị trí transformer có thể bật/tắt.

## Search space

### 1. Cell operation search

Mỗi cell có các tham số kiến trúc dạng `alpha`, sau đó lấy softmax để thành xác suất chọn operation.

Các operation cho normal cell:

```text
none, Dynamic_convOPS, identity, cweight, dil_conv, dep_conv, shuffle_conv, conv
```

Các operation cho down cell:

```text
down_Dynamic_convOPS, avg_pool, max_pool, down_cweight, down_dil_conv, down_dep_conv, down_conv
```

Các operation cho up cell:

```text
up_Dynamic_convOPS, up_cweight, up_dep_conv, up_conv, up_dil_conv
```

Với `meta_node_num = 4`, số mixed edges trong mỗi cell là:

\[
K = \sum_{i=0}^{3} (2+i) = 14
\]

Do đó model học các ma trận:

\[
\alpha_{normal} \in \mathbb{R}^{14 \times |OP_{normal}|}
\]

\[
\alpha_{down} \in \mathbb{R}^{14 \times |OP_{down}|}
\]

\[
\alpha_{up} \in \mathbb{R}^{14 \times |OP_{up}|}
\]

### 2. Transformer connection search

Mỗi vị trí transformer có một quyết định nhị phân OFF/ON:

\[
\alpha^{conn}_i \in \mathbb{R}^{2}
\]

Sau softmax:

\[
p_i = P(connection_i = ON)
\]

Khi xuất genotype cuối cùng, connection được bật nếu:

\[
P(ON) > P(OFF)
\]

### 3. Transformer configuration search

Mỗi transformer connection còn search cấu hình transformer:

| Config | `d_model` | `n_head` | `expansion` | `d_ff` |
|---:|---:|---:|---:|---:|
| 0 | 32 | 2 | 2 | 64 |
| 1 | 64 | 4 | 4 | 256 |
| 2 | 128 | 4 | 4 | 512 |
| 3 | 256 | 8 | 4 | 1024 |

Mỗi connection có:

\[
\alpha^{cfg}_i \in \mathbb{R}^{4}
\]

Cấu hình cuối cùng được chọn bằng:

\[
cfg_i^* = \arg\max_j \; softmax(\alpha^{cfg}_i)_j
\]

Vì script đang dùng `--transformer_type swin`, loại transformer cố định là Swin. Nếu dùng `both` thì code còn có thêm search giữa Deformable và Swin.

## Quy trình search 2 giai đoạn

Tổng cộng chạy 60 epoch. Biến điều khiển là:

```bash
--arch_after 30
```

Trong code:

```python
train_arch = epoch >= args.arch_after
```

Vì epoch bắt đầu từ 0, nên chia như sau.

## Giai đoạn 1: 30 epoch đầu, epoch 0 đến 29

Mục tiêu của giai đoạn này là huấn luyện trọng số mạng trước, chưa cập nhật architecture parameters.

Trong giai đoạn này:

- `train_arch = False`.
- Các architecture parameters bị khóa gradient bằng `requires_grad_(False)`.
- Chỉ update weight parameters của model bằng optimizer SGD.
- Dữ liệu dùng là `train_queue`.
- Loss dùng để update weight là segmentation loss `BCEDiceLoss` vì script truyền `--loss bcedice`.

Với deep supervision đang bật mặc định, loss weight là tổng loss trên toàn bộ prediction heads:

\[
L_{weight} = \sum_{s} L_{seg}(\hat{y}_s, y)
\]

Nếu không dùng deep supervision thì chỉ lấy output cuối:

\[
L_{weight} = L_{seg}(\hat{y}_{last}, y)
\]

Với `BCEDiceLoss`, công thức trong code là:

\[
L_{seg} = 0.5 \cdot L_{BCEWithLogits} + 1.0 \cdot L_{Dice}
\]

Trong đó:

\[
L_{Dice} = 1 - \frac{1}{B}\sum_{b=1}^{B}
\frac{2\sum_k \sigma(x_{bk})y_{bk} + \epsilon}
{\sum_k \sigma(x_{bk}) + \sum_k y_{bk} + \epsilon}
\]

Giai đoạn này giúp weight ổn định trước khi cho architecture search can thiệp. Nói ngắn gọn: 30 epoch đầu là warm-up cho trọng số mạng.

## Giai đoạn 2: 30 epoch sau, epoch 30 đến 59

Từ epoch 30 trở đi, model vừa update weight vừa update architecture.

Mỗi batch thực hiện hai bước.

### Bước A: update weight trên train batch

Giống giai đoạn 1:

\[
L_{weight} = \sum_s L_{seg}(\hat{y}_s, y)
\]

Sau đó backprop qua weight parameters và gọi:

```python
optimizer_weight.step()
```

### Bước B: update architecture trên validation/search batch

Code lấy thêm một batch từ `val_queue`, gọi là `input_search`, `target_search`. Batch này dùng để cập nhật architecture parameters.

Trước hết tính segmentation loss trên validation/search batch:

\[
f_1 = L_{seg}^{search}
\]

Lưu ý: trong code biến này tên là `dice_loss`, nhưng với script hiện tại nó thật sự là `BCEDiceLoss`, vì `criterion = BCEDiceLoss()`.

Sau đó tính 3 objective Pareto:

\[
f(x) = [f_1(x), f_2(x), f_3(x)]
\]

Tất cả đều được minimize.

## Pareto objective hiện tại

### Thành phần 1: segmentation error

\[
f_1 = L_{seg}^{search}
\]

Với run hiện tại:

\[
f_1 = 0.5 \cdot L_{BCEWithLogits} + 1.0 \cdot L_{Dice}
\]

Mục tiêu: kiến trúc phải cho kết quả segmentation tốt trên validation/search batch.

### Thành phần 2: complexity objective

Mỗi transformer connection có xác suất bật `p_i`. Code dùng Gumbel-Softmax trên `alphas_transformer_connections` để lấy xác suất connection trong objective complexity.

Với mỗi connection `i`:

\[
p_i = P(connection_i = ON)
\]

Nếu có search transformer config, expected complexity của connection `i` là:

\[
C_i = \sum_j q_{ij} \cdot cost_j \cdot (1 + \gamma i)
\]

Trong đó:

- \(q_{ij}\) là xác suất chọn config `j` tại connection `i`.
- \(cost_j\) lấy từ bảng complexity lookup của transformer config.
- \(\gamma\) là positional bias factor. Trong `train.py` default là `0.05`; script không truyền tham số này nên dùng `0.05`.

Complexity có trọng số theo xác suất bật connection:

\[
C_{total} = \sum_i p_i C_i
\]

Code còn tính expected number of active connections:

\[
r_{conn} = \frac{\sum_i p_i}{N}
\]

Và complexity ratio:

\[
r_{comp} = clamp\left(\frac{C_{total}}{100N}, 0, 1\right)
\]

Objective complexity cuối cùng:

\[
f_2 = 0.5 \cdot r_{conn} + 0.5 \cdot r_{comp}
\]

Mục tiêu: giảm số connection transformer được bật và giảm độ nặng của cấu hình transformer.

### Thành phần 3: binary entropy regularization cho connection

Phần này hiện tại đã được thay từ variance sang entropy. Script cũng truyền rõ:

```bash
--diversity_loss_type "entropy"
```

Với mỗi connection:

\[
p_i = P(connection_i = ON)
\]

Binary entropy loss:

\[
L_{bin}
=
-
\frac{1}{N}
\sum_{i=1}^{N}
\left[
p_i \log p_i
+
(1-p_i)\log(1-p_i)
\right]
\]

Trong code có normalize bằng \(\log 2\):

\[
f_3 = \frac{L_{bin}}{\log 2}
\]

Do đó \(f_3 \in [0,1]\):

- \(f_3 = 1\) khi \(p_i = 0.5\), tức connection còn phân vân.
- \(f_3 \approx 0\) khi \(p_i \rightarrow 0\) hoặc \(p_i \rightarrow 1\), tức connection đã rõ OFF hoặc ON.

Mục tiêu: ép mỗi transformer connection ra quyết định nhị phân rõ ràng.

## Scalarization: ghép 3 objective thành architecture loss

Script dùng mặc định `weighted_sum`, vì không truyền `--pareto_scalarization`.

Các weight trong script:

```bash
--pareto_weight_dice 0.5
--pareto_weight_complexity 0.25
--pareto_weight_connection 0.25
```

Code normalize tổng weight về 1, nhưng ở đây tổng đã bằng 1. Architecture loss là:

\[
L_{arch}
= 0.5 f_1 + 0.25 f_2 + 0.25 f_3
\]

Sau đó backprop qua architecture parameters:

```python
a_loss.backward()
optimizer_arch.step()
```

Ý nghĩa:

- \(f_1\): giữ chất lượng segmentation.
- \(f_2\): phạt kiến trúc quá nặng hoặc bật quá nhiều transformer connection.
- \(f_3\): phạt connection còn lưng chừng, ép về ON/OFF rõ ràng.

## Gumbel-Softmax và annealing

Script bật:

```bash
--gumbel_anneal
--gumbel_temperature 1.0
--gumbel_temp_min 0.3
```

Trong mỗi epoch, temperature được anneal tuyến tính theo tiến độ epoch và không thấp hơn `0.3`.

Ý nghĩa:

- Temperature cao: xác suất mềm hơn, exploration nhiều hơn.
- Temperature thấp: quyết định sắc hơn, gần discrete hơn.

Trong complexity objective, Gumbel-Softmax được dùng cho transformer connection probability, giúp objective nhìn thấy expected cost của các lựa chọn ON/OFF theo cách khả vi.

## Cách chọn kiến trúc cuối cùng

Sau khi hết 60 epoch, code gọi:

```python
_print_final_architecture(model, logger)
_export_genotype(model, logger, args.save_path, args)
```

Kiến trúc cuối được xuất ra `discovered_genotype.txt` trong thư mục `search_exp/...`.

### Chọn transformer connection

Với mỗi connection `i`:

\[
connection_i = ON \quad \text{nếu} \quad P(ON) > P(OFF)
\]

Nếu ON thì index `i` được đưa vào `transformer_connections`.

### Chọn transformer config

Với mỗi connection:

\[
cfg_i^* = \arg\max_j \; softmax(\alpha^{cfg}_i)_j
\]

Config được lưu gồm `d_model`, `n_head`, `d_ff`, `expansion`.

### Chọn operation trong cell

Với normal/down/up cell, code lấy softmax alpha rồi chọn operation có xác suất lớn nhất trên từng edge.

Với normal-down hoặc normal-up cell, code so sánh operation normal với operation down/up tương ứng. Operation nào có score lớn hơn sau normalize thì được giữ.

Sau đó, với mỗi meta node, chỉ giữ top 2 edges có score cao nhất:

\[
E_i^* = top2(E_i)
\]

Vì `meta_node_num = 4`, mỗi cell genotype cuối có 4 node, mỗi node giữ 2 input edges.

## Tóm tắt ngắn

Quy trình hiện tại là search NAS 2 giai đoạn:

1. Epoch 0 đến 29: chỉ train weight bằng `BCEDiceLoss`, chưa update architecture.
2. Epoch 30 đến 59: train weight trên train batch, đồng thời train architecture trên validation/search batch bằng Pareto loss.

Pareto loss hiện tại:

\[
L_{arch}
= 0.5 L_{seg}^{search}
+ 0.25 f_{complexity}
+ 0.25 f_{entropy}
\]

Trong đó entropy là binary entropy regularization mới thay, dùng để ép transformer connections về quyết định rõ ràng ON/OFF.
