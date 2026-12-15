# RCM2 — chạy và đọc kết quả

RCM2 = RCM + **hiệp phương sai từ cặp thuốc thay thế (S1)** + **chặn độ lớn bước gộp (S3)**.
Mục tiêu: giữ mức 0.311 ở shuffled và kéo head-to-tail vượt OPCM 0.590.

Không sửa `src/training/rcm.py`, `src/training/train_cil.py` hay file config nào. Run baseline
(`outputs/rcm_tddi_seed0`) giữ nguyên, nên so sánh được trực tiếp.

## 1. Vì sao làm hai thay đổi này

Chẩn đoán từ run baseline: phép gộp **khuếch đại** cập nhật của expert **15–33 lần** ở lớp Linear
đầu tiên, và ở shuffled con số này còn tăng dần qua các task (18.9 → 32.8). Nguyên nhân: 3780 đặc
trưng cặp thuốc rất thưa, nên một task để lại nhiều hướng đầu vào gần như không có phương sai, và
`C (S + C + λI)⁻¹` phát nổ ở đúng những hướng đó.

**S1** sửa tận gốc. Đặc trưng của một cặp thuốc là hàm đại số của 60 mô tả phân tử của từng thuốc
(đã kiểm chứng trên `data/validation_extracted.parquet`, sai số tối đa 5e-4 đúng bằng mức làm tròn
khi lưu):

| Dạng cột | Số cột | Giá trị |
|---|---|---|
| `A*B` | 3600 | `d_a[A] × d_b[B]` |
| `X+X` | 60 | `d_a[X] + d_b[X]` |
| `Xex` | 60 | `d_b[X]` |
| `X` (trần) | 60 | `d_a[X]` |

Nên chỉ cần bảng `drug_id → 60 số` (khoảng 1 MB, **2864 thuốc**, hơn **8 triệu cặp có thứ tự**) là
sinh được đầu vào của bất kỳ cặp nào. Không nhãn, không lưu mẫu, không cần RDKit, nên vẫn
exemplar-free. Rồi `C ← (C + γ·C_proxy) / (1 + γ)`. Phép chuẩn hóa trace giữ nguyên trọng số của
`C` như baseline, nên **γ = 0 cho đúng kết quả baseline**.

**S3** là lưới an toàn: sau khi chiếu, thu nhỏ để `‖cập nhật giữ lại‖ ≤ τ · ‖cập nhật expert‖`.
Tỉ lệ **trước khi chặn** vẫn được ghi vào `rcm_h1.csv`, và log in ra số lớp bị chặn ở mỗi task, nên
phân biệt được công của S1 với công của S3.

## 2. Chạy trên server cũ (có GPU)

```bash
cd /media/neeyu/hien_31/CMM_DDI/tddi_cl
source .venv/bin/activate
git pull

bash scripts/run_rcm2.sh table     # dựng bảng mô tả thuốc, khoảng 1-3 phút, chỉ làm một lần
bash scripts/run_rcm2.sh check     # dữ liệu + recipe + CUDA + cặp thay thế; KHÔNG train
bash scripts/run_rcm2.sh start     # head-to-tail trước, rồi shuffled; khoảng 8-9 giờ
bash scripts/run_rcm2.sh status    # tiến độ;  follow = xem log trực tiếp
bash scripts/run_rcm2.sh resume    # nếu bị ngắt giữa chừng
```

`check` phải in ra `[CHECK] ... proxy pairs and CUDA ok`. Nếu nó in `building source shards` thì
dừng lại: dữ liệu H2T hoặc shuffled bị thiếu.

Giống baseline: chờ tới khi còn ít nhất 10 GB RAM trống mới chạy, tự chạy lại không giới hạn nếu bị
giết vì hết RAM, và tối đa 3 lần với lỗi thật.

Kết quả: `outputs/rcm2_tddi_seed0/RCM_RESULTS.md`, và gửi file
`outputs/rcm2_tddi_seed0/rcm_review.zip`.

## 3. Tham số

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--gamma` | 1.0 | Trọng số của cặp thay thế. 0 = baseline RCM |
| `--tau` | 1.0 | Chặn bước gộp. Số âm = tắt |
| `--proxy-pairs` | 30000 | Số cặp thay thế mỗi member (nhiều hơn 3780 chiều đầu vào) |
| `--proxy-seed` | 20261215 | Mỗi member dùng một mẫu khác nhau |

Đây là **giá trị đoán đầu tiên, chưa chọn theo validation**. Việc chọn theo validation để sau, khi
phương pháp đã ổn định. Muốn tách riêng tác dụng của từng thay đổi thì chạy thêm:

```bash
# chỉ S1
.venv/bin/python src/training/rcm2.py run --root outputs/rcm2_s1_only --tau -1
# chỉ S3
.venv/bin/python src/training/rcm2.py run --root outputs/rcm2_s3_only --gamma 0
```

## 4. Đọc kết quả

Bảng trong `RCM_RESULTS.md` đã có sẵn dòng tham chiếu **RCM baseline** cùng OPCM / MagMax / TIES / ER.

| Head-to-Tail | Shuffled | Kết luận | Việc tiếp theo |
|---|---|---|---|
| ≥ 0.590 | ≥ 0.31 | Đạt cả hai mục tiêu | Ablation và thêm seed |
| 0.556–0.590 | ≥ 0.31 | S1 có tác dụng nhưng chưa đủ cho H2T | Thêm S4: bảo vệ không gian task cũ kiểu OPCM |
| tăng | **giảm** | Dè dặt quá tay | Giảm `--gamma`, hoặc chỉ trộn proxy vào `S` |
| ≈ không đổi | ≈ không đổi | Khuếch đại không phải nguyên nhân thật | Bỏ hướng này, chuyển sang S4 |

Với một seed, chênh lệch dưới **0.02** vẫn coi là nhiễu.

Hai chỗ cần xem thêm trong log và `rcm_h1.csv`:

- Dòng `task=N merge: clamped K/L layers (max pre-clamp ratio R)`. Nếu **R giảm về gần 1** thì S1
  đã chữa được khuếch đại và S3 gần như không phải can thiệp.
- Cột `retained_layer_first` trong `rcm_h1.csv`: baseline là 15–33, kỳ vọng sau S1 là gần 1.

## 5. Điều cần trung thực khi viết bài

Ở run baseline, nhánh phụ `avg` và `fisher` (cũng được hưởng restart) **cũng vượt MagMax** ở
shuffled (0.293 so với 0.243). Nghĩa là **restart đóng góp phần lớn kết quả**, còn riêng luật gộp
theo hiệp phương sai chỉ thêm **+0.018**, dưới ngưỡng nhiễu. Muốn khẳng định "hiệp phương sai tốt
hơn trung bình" thì cần thêm seed, hoặc S1 phải làm phần đóng góp đó lớn lên.
