# Phân Tích Chuyên Sâu: Cơ Sở Toán Học và Thiết Kế Hệ Thống C-FedRAG

Tài liệu này đi sâu vào **bản chất toán học**, **công thức tính toán**, và **lý do thiết kế (Motivation)** đằng sau từng module trong kiến trúc hệ thống C-FedRAG. 

---

## 1. Phát hiện Hallucination bằng NLI (Natural Language Inference)

### Cơ chế hoạt động & Công thức
Hệ thống sử dụng mô hình **Cross-Encoder** (`cross-encoder/nli-MiniLM2-L6-H768`). Khác với Bi-Encoder (nhúng từng câu riêng biệt), Cross-Encoder nối trực tiếp Premise (Ngữ cảnh/Câu hỏi) và Hypothesis (Câu trả lời) bằng token `[SEP]`, sau đó đưa qua các lớp Transformer.

Output của mô hình là một vector logits (giá trị thô) gồm 3 chiều tương ứng với 3 nhãn: $[z_{contra}, z_{entail}, z_{neutral}]$.
Để chuyển thành xác suất (Probability), hệ thống áp dụng hàm **Softmax**:
$$ P(y_i) = \frac{e^{z_i}}{\sum_{j=1}^{3} e^{z_j}} $$

Hệ thống rút ra `contradiction_score` = $P(y_{contra})$.
- **Fallback Rule (Input-conflicting):** So sánh câu hỏi và câu trả lời. Nếu $P(y_{contra}) \ge 0.5$ $\rightarrow$ Hallucination.
- **RAG Rule (Fact-conflicting):** So sánh Sự thật (Fact) và Câu trả lời. Nếu $P(y_{contra}) \ge 0.85$ $\rightarrow$ Hallucination.

### Tại sao lại thiết kế như vậy?
1. **Tại sao dùng Cross-Encoder?** Cross-Encoder cho phép các token của Premise và Hypothesis tương tác (cross-attention) với nhau ngay từ lớp mạng đầu tiên, mang lại độ chính xác cao hơn rất nhiều so với việc chỉ so sánh 2 vector độc lập (như Bi-encoder).
2. **Tại sao có 2 ngưỡng (0.5 và 0.85)?** Khi so sánh với RAG Fact, sự thật là tuyệt đối, nên đòi hỏi sự mâu thuẫn phải rất rõ ràng (0.85) mới báo lỗi để tránh False Alarm. Còn khi so sánh với Prompt, câu trả lời thường tự do hơn, nên ngưỡng 0.5 giúp bắt các câu trả lời lạc đề, sai yêu cầu.

---

## 2. Truy xuất sự thật (Retrieval-Augmented Generation - RAG)

### Cơ chế hoạt động & Công thức
Dữ liệu sự thật (Atomic Facts) được nhúng thành các vector liên tục trong không gian nhiều chiều ($d = 384$) sử dụng `sentence-transformers/all-MiniLM-L6-v2`.
Khi người dùng nhận câu trả lời, câu trả lời đó được mã hóa thành query vector $\mathbf{q}$. Hệ thống tìm các vector fact $\mathbf{f}_i$ trong CSDL bằng **Cosine Similarity**:
$$ \text{CosineSim}(\mathbf{q}, \mathbf{f}_i) = \frac{\mathbf{q} \cdot \mathbf{f}_i}{\|\mathbf{q}\| \|\mathbf{f}_i\|} $$
Hệ thống sắp xếp giảm dần và lấy Top $k=3$ facts có điểm số cao nhất.

### Tại sao lại thiết kế như vậy?
Cosine Similarity đo lường **góc** giữa 2 vector thay vì khoảng cách hình học (Euclidean). Điều này cực kỳ quan trọng trong NLP vì nó loại bỏ ảnh hưởng của độ dài văn bản (một đoạn văn dài và một câu ngắn có thể mang ý nghĩa giống hệt nhau, chúng sẽ có cùng hướng vector dù độ lớn (magnitude) khác nhau).

---

## 3. Học liên kết với FedProx (Federated Proximal Optimization)

### Cơ chế hoạt động & Công thức
Trong Federated Learning truyền thống (FedAvg), các thiết bị cục bộ (client) tự huấn luyện bằng hàm mất mát tiêu chuẩn $F_k(w)$ (ở đây là `BCEWithLogitsLoss` vì ta phân loại Nhãn Đúng/Sai).
Tuy nhiên, C-FedRAG áp dụng thuật toán **FedProx**. FedProx thêm một **Proximal Term** vào hàm mục tiêu tối ưu cục bộ:
$$ h_k(w) = F_k(w) + \frac{\mu}{2} \|w - w_{global}\|^2 $$
Trong đó:
- $w$ là trọng số cục bộ đang train.
- $w_{global}$ là trọng số tải về từ Global Server ở đầu chu kỳ.
- $\mu = 0.01$ là hệ số kiểm soát (Proximal parameter).

### Tại sao lại thiết kế như vậy?
**Giải quyết Non-IID Data (Dữ liệu không đồng nhất):** Trong thực tế, dữ liệu chat của người dùng A rất khác người dùng B. Nếu train bình thường, mô hình của A sẽ "quên" kiến thức chung và hội tụ về một điểm quá đặc thù của A (gọi là **Client Drift**).
Đại lượng $\frac{\mu}{2} \|w - w_{global}\|^2$ đóng vai trò như một sợi dây thun. Nó phạt (penalize) mô hình nếu trọng số $w$ di chuyển quá xa so với $w_{global}$, giúp duy trì sự ổn định trên toàn mạng lưới phân tán.

---

## 4. Tối ưu hóa tham số với LoRA (Low-Rank Adaptation)

### Cơ chế hoạt động & Công thức
Việc gửi toàn bộ hàng tỷ tham số của LLM qua mạng là bất khả thi. LoRA đóng băng trọng số gốc $W_0 \in \mathbb{R}^{d_{in} \times d_{out}}$ và chỉ học một lượng thay đổi $\Delta W$ thông qua 2 ma trận phân rã cấp thấp (Low-Rank):
$$ W_{new} = W_0 + \frac{\alpha}{r} (B \times A) $$
Trong đó:
- $A \in \mathbb{R}^{r \times d_{in}}$ (Ma trận chiếu xuống chiều không gian nhỏ)
- $B \in \mathbb{R}^{d_{out} \times r}$ (Ma trận chiếu ngược lên không gian ban đầu)
- $r = 4$ (Rank), $\alpha = 32$. Scale factor = $\frac{\alpha}{r} = 8.0$.

### Tại sao lại thiết kế như vậy?
- **Tiết kiệm tài nguyên:** Thay vì train $d_{in} \times d_{out}$ tham số, hệ thống chỉ train $r \times (d_{in} + d_{out})$ tham số. Ví dụ: Nếu $1000 \times 1000$ = 1.000.000 tham số, giảm xuống rank 4 chỉ còn $4 \times (1000 + 1000) = 8000$ tham số (giảm 99.2%).
- **Scale factor ($\frac{\alpha}{r}$):** Hệ số nhân $8.0$ giúp tín hiệu gradient (đạo hàm) được phóng đại, cho phép phần tinh chỉnh (fine-tuning) ảnh hưởng đủ mạnh lên dự đoán của mô hình mà không cần tốn nhiều epoch.

---

## 5. Khởi tạo và Tổng hợp ma trận bằng ILoRA (QR Decomposition)

### Cơ chế Khởi tạo (QR Initialization)
Thay vì khởi tạo $A \sim \mathcal{N}(0, 0.01)$ (ngẫu nhiên phân phối chuẩn), C-FedRAG tạo một ma trận ngẫu nhiên $M$ và thực hiện phân rã QR (QR Decomposition):
$$ M = Q \times R $$
$Q$ là ma trận có các cột trực giao (orthonormal basis) thỏa mãn $Q^T Q = I$. Hệ thống gán $A = Q^T$.

### Cơ chế Tổng hợp (Concatenated QR Aggregation)
Thay vì dùng trung bình cộng (FedAvg) cho ma trận $A$, Server gộp (concatenate) tất cả $K$ ma trận $A$ từ $K$ clients:
$$ A_{cat} = \begin{bmatrix} A_1 \\ A_2 \\ \dots \\ A_K \end{bmatrix} \in \mathbb{R}^{(K \cdot r) \times d_{in}} $$
Server thực hiện phân rã QR trên $A_{cat}^T$:
$$ A_{cat}^T = Q_{global} \times R_{global} $$
Sau đó trích xuất Global $A$ từ các cột trực giao tốt nhất của $Q_{global}$: $A_{global} = Q_{global}[:, :r]^T$.

### Tại sao lại thiết kế như vậy?
- **Khởi tạo:** Trong môi trường FL, việc các client khởi tạo $A$ ngẫu nhiên và độc lập dẫn đến **Initialization-Induced Instability** (Bất ổn do khởi tạo). Việc phân rã QR ép tất cả các client bắt đầu từ một "không gian con" (subspace) có tính trực giao, giúp việc gộp (aggregation) sau này không bị lệch pha.
- **Tổng hợp:** Trung bình cộng các ma trận $A$ (như FedAvg) sẽ làm suy giảm cấu trúc rank và triệt tiêu thông tin đặc trưng của từng client. Việc ghép (concatenate) rồi phân rã QR giúp tìm ra một không gian con duy nhất (subspace) phản ánh chính xác nhất kiến thức tổng hợp từ tất cả các hướng dữ liệu khác nhau.

---

## 6. HITL Active Learning (Cơ chế học chủ động)

### Cơ chế tính Uncertainty (Độ bất định)
Dựa vào xác suất của NLI Detector $P(y_{contra})$, hệ thống đo lường độ bất định. Nếu $0.35 \le P(y_{contra}) \le 0.65$, mô hình ở trạng thái "không chắc chắn" (vùng xám giữa Đúng và Sai).

### Cơ chế Correction Oversampling
Khi truy vấn Database (`chat_logs`), nếu có những mẫu người dùng gán nhãn ngược với dự đoán của máy:
- **False Positive (Báo động giả):** Máy tính điểm mâu thuẫn cao, nhưng user bảo Đúng.
- **False Negative (Bỏ lọt lỗi):** Máy tính điểm an toàn, nhưng user bảo Sai.
Các mẫu này được sao chép (nhân bản) 3 lần (`OVERSAMPLE_CORRECTION_FACTOR = 3`) trong tập batch training.

### Tại sao lại thiết kế như vậy?
- **Giảm gánh nặng cho người dùng:** Thay vì hỏi user liên tục, hệ thống chỉ kích hoạt lời kêu gọi (Huy hiệu cam ⚡) khi nó thực sự "bối rối". Những mẫu nằm ở ranh giới quyết định (Decision Boundary) này mang lại lượng Information Gain (thu thập thông tin) lớn nhất khi cập nhật trọng số (theo lý thuyết Active Learning).
- **Trọng số phạt (Oversampling):** Bằng cách nhân bản các mẫu sai, mô hình sẽ bị "phạt" nặng hơn (Loss lớn hơn) nếu tiếp tục dự đoán sai trên những mẫu này. Điều này ép các tham số LoRA phải uốn nắn đường biên quyết định (Decision Boundary) để bao phủ và sửa lại các sai lầm trong quá khứ, giải thích tại sao *Correction Rate* giảm dần theo thời gian trong các báo cáo thesis.
