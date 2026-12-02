# OUR · Continual model merging bằng phép chiếu có giới hạn

Đã triển khai cho DDINet head-to-tail. Chỉ tiêu chính là Full Macro-F1 của ensemble ba member trên 178 lớp ở task 7. Đối chứng thuật toán là OPCM và phép nội suy trọng số đơn giản.

## Chạy trên server

```bash
source .venv/bin/activate
bash scripts/run_our_ddinet_head_to_tail_full.sh check
bash scripts/run_our_ddinet_head_to_tail_full.sh start
bash scripts/run_our_ddinet_head_to_tail_full.sh status
bash scripts/run_our_ddinet_head_to_tail_full.sh follow
```

Mỗi lần `start` tạo run mới, train 8 expert cho mỗi fold (24 checkpoint cho ba nhánh dùng chung). Mỗi expert dùng chung khởi tạo trong fold và chọn epoch bằng validation Macro-F1 trên lớp của task đó. Sau khi lưu và đọc lại checkpoint, cả ba nhánh merge ngay ở cùng boundary, dùng cùng head và thống kê BatchNorm. Run lưu khởi tạo và expert vào `opcm/member_<m>/experts/`.

Kết quả chính nằm trong `comparison_summary.json` và ba hàng task 7 của `macro_f1_comparison.csv`. Mỗi nhánh lấy xác suất trung bình của ba member trên cùng ID mẫu test trước khi tính Macro-F1. File `audit/member_<m>/task_<t>.json` ghi các chẩn đoán validation, SHA256 checkpoint dùng chung và số hướng OUR phải giới hạn ở từng ma trận. ZIP để review chỉ gồm JSON và CSV.

## Điều cần kiểm chứng

| Final Macro-F1, head-to-tail | T-DDI | DDINet | MFP-Siamese |
| --- | ---: | ---: | ---: |
| OPCM | 0.082172 | 0.003996 | 0.012269 |
| Task Arithmetic | 0.208722 | 0.202022 | 0.339694 |
| TIES | 0.231388 | 0.203080 | 0.310899 |

OPCM thấp trên cả ba backbone. Từ điểm cuối này chưa thể biết mô hình quên lớp cũ, học yếu lớp mới hay gặp lỗi khi ghép head với backbone. Chẳng hạn, expert mới có thể phân loại tốt khi chỉ chọn giữa các lớp của task mình, nhưng thường xuyên thua điểm của lớp cũ khi mở toàn bộ head. [Bảng thực nghiệm](MACRO_F1_METHOD_BACKBONE_COMPARISON.md)

OPCM trong repo tính SVD trên độ lệch trọng số của model đã merge so với khởi tạo chung. Nó biểu diễn độ lệch của expert mới trong hệ trục đó, triệt đường chéo và khối trội, ghép trở lại rồi điều chỉnh độ lớn. Đảo vai hai model sẽ đưa phần bị lọc sang model cũ. Hai hướng chiếu đều đã được nghiên cứu trong continual model merging, đặc biệt là DOP. [Paper OPCM](https://arxiv.org/abs/2501.09522) · [Paper DOP](https://proceedings.neurips.cc/paper_files/paper/2025/hash/37d9f19150fce07bced2a81fc87d47a6-Abstract-Conference.html)

## Đề xuất

Giả thuyết là có thể tiếp nhận nhiều tín hiệu của expert mới hơn nếu chỉ hạn chế **mức suy giảm trên các hướng trội cũ**. Một cập nhật tăng cường hướng cũ được đi qua. Một cập nhật ngược hướng vẫn có thể đi qua một phần. Đây là cách kết hợp ý tưởng dùng hướng riêng của task và phân biệt dấu xung đột, với giới hạn đặt tương đối theo độ lớn từng hướng. Tính mới so với toàn bộ tài liệu và lợi ích trên DDI đều cần được đánh giá thêm. [Task Singular Vectors](https://arxiv.org/abs/2412.00081) · [TIES-Merging](https://arxiv.org/abs/2306.01708)

1. Trong mỗi fold, train expert task 0 từ khởi tạo ngẫu nhiên, rồi dùng nó làm base $W_0$. Expert task 1–7 fine-tune độc lập từ base này. Task 0 không có task vector. Model đầu tiên là expert task 0. Sau mỗi task mới, chỉ dùng expert hiện tại và model đã merge trước đó để cập nhật các trọng số backbone. Quá trình merge không cần mẫu cũ hoặc gradient. Nhánh OPCM trong thí nghiệm này là biến thể base task 0 (`opcm_base="task0"`), khác với OPCM trung thành với paper trong bảng chính, nơi mọi expert xuất phát từ khởi tạo ngẫu nhiên.
2. Xét một ma trận trọng số. Gọi $W_0$ là base task 0, $M$ là trọng số đã merge và $E$ là trọng số của expert mới. Thử cập nhật nội suy $D=(E-M)/2$. Lấy tối đa 8 bộ ba hướng riêng có giá trị dương lớn nhất $(u_i,s_i,v_i)$ của $M-W_0$ bằng SVD.
3. Với từng hướng được chọn, tính $d_i=u_i^T D v_i$. Nếu $d_i < -0.1s_i$, nâng hệ số đó lên $-0.1s_i$. Ghép tất cả các thành phần bằng công thức

$$
M' = M + D + \sum_i \max(0,-0.1s_i-d_i)u_i v_i^T.
$$

4. Các vector tham số backbone một chiều dùng cùng nội suy. Với ma trận có độ lệch cũ bằng 0, tổng hiệu chỉnh rỗng. Giữ policy head 178 lớp của merging: mỗi expert sở hữu các hàng của task mình, chỉ mở các lớp đã thấy. Với BatchNorm, dùng cách gộp thống kê hiện tại của repo. Các giá trị 8, 0.1 và 1/2 là cấu hình thử đầu tiên, chưa được chọn từ kết quả test.

Do các ma trận $u_i v_i^T$ trực chuẩn theo tích Frobenius, hệ số của $M'-W_0$ trên mỗi hướng được chọn bằng $s_i+\max(d_i,-0.1s_i)\geq 0.9s_i$. Đây là giới hạn **cho một bước merge, trên các hướng đã chọn**. Hệ trục có thể đổi qua task, và Macro-F1 lớp cũ vẫn có thể giảm.

## Thí nghiệm quyết định

Ưu tiên DDINet head-to-tail để chẩn đoán vì OPCM có điểm thấp nhất ở backbone này. Dùng chung checkpoint expert, từng fold, head ownership, BatchNorm và cùng các mẫu khi so sánh. Tại từng task, chấm trên validation cả lớp cũ lẫn lớp mới với head mở cho mọi lớp đã thấy. Tính F1 từng lớp trên toàn bộ tập trước khi lấy trung bình riêng cho hai nhóm. Ở task 0, chỉ có nhóm mới.

| So sánh | Câu hỏi |
| --- | --- |
| Model trước và sau merge, trên cùng các mẫu lớp cũ | Khả năng nhận diện lớp cũ giảm ở bước nào? |
| Expert mới và model sau merge, cùng mask chỉ mở task mới | Merge có làm mất khả năng phân biệt bên trong task mới? |
| Model sau merge, mask task mới và mask toàn bộ lớp đã thấy, trên cùng các mẫu mới | Lớp cũ có lấn át lớp mới khi cạnh tranh trong fixed head? |
| OPCM, nội suy đơn thuần và nội suy kèm phép chiếu đề xuất | Phần cải thiện đến từ đổi cách ghép hay thực sự đến từ phép chiếu? |

Ghi thêm tỷ lệ hướng bị chặn theo layer. Nếu tỷ lệ bằng 0 ở mọi layer thì OUR và phép nội suy cho cùng trọng số. Chốt thiết kế bằng validation, sau đó báo Full test Macro-F1 tại task 7 cho cả ba backbone. ER có thể giữ làm mốc tham khảo cho nhóm phương pháp dùng replay.
