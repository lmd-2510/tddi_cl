# OUR · Experience Replay với hiệu chỉnh điểm theo lớp

**Mục tiêu chính là Full Macro-F1 của ensemble ở task 7**, trên toàn bộ mẫu test của 178 loại tương tác, với coverage 100%. `our` là tên thử nghiệm cho cách ghép dưới đây. Ba backbone dùng cùng một quy tắc chọn lớp.

## Vì sao bắt đầu từ ER

ER đứng đầu cả sáu cột trong bảng hiện tại. Các số dưới đây là **kết quả ER đã đo**. [Bảng Macro-F1 của nghiên cứu](MACRO_F1_METHOD_BACKBONE_COMPARISON.md)

| Protocol | T-DDI | DDINet | MFP-Siamese |
| --- | ---: | ---: | ---: |
| Head-to-tail | 0.500563 | 0.521134 | 0.653147 |
| Shuffled, seed 0 | 0.487344 | 0.609275 | 0.673832 |

Điều có thể rút ra là ER tạo được một mốc so sánh mạnh trên cả ba backbone. Điều cần kiểm chứng là **ER có học được tín hiệu về lớp hiếm nhưng vẫn chọn nhầm lớp vì điểm giữa các lớp chưa cân bằng hay không**. Nếu đặc trưng của hai loại tương tác vốn không phân biệt được, thay đổi điểm ở đầu ra có thể ít tác dụng.

Ở task 7 có 158 lớp cũ và 20 lớp mới. ER trong repo lấy số lượt replay bằng số lượt lấy mẫu hiện tại trong mỗi epoch. Tính trung bình theo lớp, một lớp mới nhận số lượt xuất hiện gấp `158/20 = 7.9` lần một lớp cũ. Từng lớp cụ thể còn lệch do tần suất trong mỗi nhóm. Đây là ví dụ về phân bố mẫu khi train, chưa đủ để kết luận mô hình luôn thiên về lớp mới.

## Những ý tưởng kế thừa

| Công trình | Phần dùng cho OUR |
| --- | --- |
| Chaudhry et al., *On Tiny Episodic Memories in Continual Learning* (2019) | Dùng ER học chung từ dữ liệu task hiện tại và ví dụ trong bộ nhớ. OUR dùng đúng sampler và ngân sách ER đã chạy trên DDI. [Paper ER](https://arxiv.org/abs/1902.10486) |
| Wu et al., *Large Scale Incremental Learning* (CVPR 2019) | BiC cho thấy có thể học phép sửa độ lệch giữa điểm lớp cũ và mới trên validation. OUR dùng một hệ số cho tỷ lệ giữa hai nhóm sau khi đã có xác suất. [Paper BiC](https://arxiv.org/abs/1905.13260) |
| Menon et al., *Long-tail Learning via Logit Adjustment* (ICLR 2021) | Điều chỉnh logit dựa trên tần suất lớp. OUR tách tần suất thành phần giữa nhóm và phần bên trong nhóm, rồi chọn riêng độ mạnh của từng phần bằng validation Macro-F1. [Paper logit adjustment](https://openreview.net/pdf?id=37nvvqkCo5) |

Phần đề xuất cho thí nghiệm DDI là phép tách hai thành phần theo cách ER lấy mẫu, áp dụng sau ensemble và giữ ER nguyên bản trong tập phương án để đối chứng. Muốn khẳng định tính mới so với toàn bộ tài liệu hoặc lợi thế thực nghiệm cần thêm bằng chứng.

## Dữ liệu đi như thế nào

1. Mỗi member học bằng ER, fixed head 178 lớp và chỉ mở các lớp đã gặp. Giữ nguyên preprocessing, optimizer và lịch train của ER cho backbone đó. Bộ nhớ ER là 27.778 ví dụ/member, tổng cộng 83.334 slot cho ba member.
2. Sau mỗi task, lấy dự đoán validation trên các lớp đã gặp. Mỗi mẫu chỉ có một dự đoán từ member giữ fold đó làm validation. Ghép ba phần này tạo thành tập *out-of-fold* (OOF). Tần suất và hai hệ số đều lấy từ OOF ở đúng task đang xét.
3. Thử các mức hiệu chỉnh trên OOF, chọn mức có Full Macro-F1 cao nhất rồi ghi vào `task_<t>/frozen_rule.json`. Ở task 0 chỉ có nhóm mới nên chỉ thử phần bên trong nhóm.
4. Trên test, ba member dự đoán cho cùng một mẫu. Lấy xác suất trung bình của ba member, áp dụng quy tắc đã lưu, chọn lớp có điểm cao nhất. Mỗi mẫu đều nhận một nhãn. Khi dùng trên mẫu mới, cần lưu một hệ số cho mỗi lớp đã thấy, tối đa 178 hệ số. Trọng số dùng để train task kế tiếp vẫn là trọng số ER.

OUR cần nhãn validation của **các lớp đã thấy** như protocol trong repo cho phép. Khi đánh giá bộ nhớ, cần ghi riêng quyền truy cập validation này cùng với ngân sách replay. OOF dùng một member/mẫu, còn test dùng trung bình ba member. Thay đổi này có thể làm mức hiệu chỉnh tốt nhất trên OOF kém hiệu quả hơn trên test.

## Quy tắc và điều chứng minh được

Gọi $C_t$ là tập các lớp đã thấy ở task $t$, $K$ là số lớp trong tập đó, $K_g$ là số lớp trong nhóm $g$ (cũ hoặc mới), và $p_c(x)$ là xác suất ER của lớp $c$. Đặt $w_g=1/2$ khi có hai nhóm và $w_g=1$ ở task 0. Gọi $n_c$ là số mẫu OOF của lớp $c$ và $N_g$ là tổng số mẫu OOF của nhóm. Tần suất trong nhóm được ước lượng bằng $h_{c|g}=(n_c+1)/(N_g+K_g)$. Phép cộng một cho phép xử lý cả lớp có số mẫu OOF bằng 0. Đây là ước lượng cho phân bố trong từng nhóm, nên có thể khác thành phần thực tế trong reservoir.

$$
u_g=\frac{K_g/K}{w_g},\qquad
v_c=\frac{1}{K_g h_{c|g}},\qquad
\hat y(x)=\arg\max_{c\in C_t} p_c(x)\,u_{g(c)}^a\,v_c^b.
$$

- $a$ điều khiển chênh lệch **cũ/mới**, thử 0, 0.5, −0.5, 1 và −1. Cả hai dấu đều có mặt vì hướng lệch thực tế có thể khác theo backbone hoặc task.
- $b$ điều khiển chênh lệch **giữa các lớp cùng nhóm**, thử 0, 0.5 và 1. Với $b>0$, hai lớp cùng nhóm có xác suất ER gần bằng nhau sẽ nghiêng về lớp ít mẫu hơn.
- $(a,b)=(0,0)$ cho đúng quyết định ER, kể cả khi hai xác suất làm tròn bằng nhau trong file xuất. Khi nhiều ứng viên cùng điểm OOF, ưu tiên $|a|+b$ nhỏ nhất, tiếp theo là $|a|$ nhỏ nhất, sau đó dùng thứ tự cố định của lưới trên.

**1. Ý nghĩa của việc bù phân bố.** Với $a=b=1$, nhân hai tỷ lệ cho $u_g v_c=1/(K w_g h_{c|g})$. Đặt $q_c=w_g h_{c|g}$. Nếu xác suất ER đã được hiệu chuẩn theo phân bố lấy mẫu $q$ và phân bố đặc trưng trong mỗi lớp ổn định, quy tắc Bayes cho $p_c(x)\propto p(x|c)q_c$. Nhân với $1/(Kq_c)$ làm điểm mới tỷ lệ với $p(x|c)$. Chọn điểm lớn nhất khi đó tối ưu độ chính xác dưới phân bố lớp đồng đều, tương ứng với trung bình recall theo lớp. Macro-F1 còn phụ thuộc false positive của từng lớp, vì vậy mức hiệu chỉnh cho DDI được chọn trực tiếp theo Macro-F1. [Cơ sở của điều chỉnh theo prior](https://openreview.net/pdf?id=37nvvqkCo5)

**2. Quan hệ với ER trên tập chọn.** Gọi $F(a,b)$ là Macro-F1 đo trên toàn bộ OOF ở một task. Vì lưới chứa $(0,0)$, ta có $\max_{a,b}F(a,b)\ge F(0,0)=F_{\rm ER}$. Bất đẳng thức đúng trên OOF đã dùng để chọn. Chênh lệch test có thể dương, bằng 0 hoặc âm. Đặc biệt, các fold validation cũng được dùng để chọn checkpoint ER, nên điểm test ghép cặp mới là phép so sánh chính.

## Chạy head-to-tail

Từ thư mục gốc repo trên server đã cập nhật code, chạy T-DDI trước.

```bash
source .venv/bin/activate
bash scripts/run_our_head_to_tail_full.sh check tddi
bash scripts/run_our_head_to_tail_full.sh start tddi
bash scripts/run_our_head_to_tail_full.sh status tddi
```

- Nếu `check` in `[REUSE ER]`, chương trình đã tìm được run ER có manifest và đủ 16 file dự đoán OOF/test của 8 task. Chương trình kiểm tra hash khi đọc, dùng CPU để hiệu chỉnh và chỉ ghi sang thư mục OUR. Có thể đặt `export ER_RUN_ROOT=/duong/dan/toi/run_ER` trước khi chạy để chỉ định đúng run gốc. File ZIP chỉ có metric không chứa đủ xác suất để dùng cách này.
- Nếu thấy `[TRAIN/RESUME ER]`, chương trình dùng CUDA và pipeline ER của repo để tạo ba member cùng các dự đoán trong `outputs/our_<backbone>_head_to_tail_seed0/base_er/`. Bước `check` sẽ liệt kê asset nào còn thiếu. Muốn tiếp tục sau gián đoạn, dùng `bash scripts/run_our_head_to_tail_full.sh resume tddi`. Để theo dõi log trực tiếp, dùng `bash scripts/run_our_head_to_tail_full.sh follow tddi`.
- Đổi đối số cuối thành `ddinet` hoặc `mfp` để thử backbone tương ứng. Nếu đã đặt `ER_RUN_ROOT`, hãy đổi sang thư mục ER của đúng backbone hoặc chạy `unset ER_RUN_ROOT` để tự tìm. Lệnh `run` chạy ở foreground, thuận tiện khi xếp các backbone nối tiếp nhau trên một GPU.

## Đọc kết quả

File `outputs/our_<backbone>_head_to_tail_seed0/final_results/ensemble3_ordered_paper_table.csv` có một hàng cho mỗi task. **Hàng `task_id=7`, cột `full_macro_f1`** là số để điền vào bảng so sánh. Cột `er_macro_f1` là điểm ER chấm trên cùng mẫu và cùng checkpoint. `delta_vs_er` là hiệu OUR trừ ER trên thang 0–1.

Dùng `group_only_macro_f1` và `within_only_macro_f1` để xem hiệu quả khi chỉ bật từng thành phần. Các cột `er_old_macro_f1`, `our_old_macro_f1`, `er_new_macro_f1`, `our_new_macro_f1` giúp phân biệt tiến bộ ở lớp cũ và mới. Mỗi nhóm lấy trung bình F1 của các lớp trong nhóm, với false positive/negative tính trên **toàn bộ** test. Task 0 chưa có lớp cũ nên hai ô tương ứng trống.

ZIP `our_<backbone>_head_to_tail_seed0_metrics_review.zip` chứa bảng CSV, cấu hình nguồn, quy tắc đã chọn và điểm của từng task. Ghi nhận kết quả cho cả ba backbone, kể cả khi chênh lệch âm. Bảng lịch sử đã được xem để hình thành giả thuyết, nên một seed hoặc split độc lập sẽ cho bằng chứng xác nhận mạnh hơn khi viết báo cáo.
