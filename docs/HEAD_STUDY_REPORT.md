# Báo cáo nghiên cứu head: vì sao model merging thua CL trên DDI-CIL

*Chẩn đoán ngày 06/12/2026 trên DDINet, head-to-tail, seed 0, ensemble ba member, stratified 3-fold với fold seed 42. Cập nhật tiến độ ngày 18/12/2026.*

Các số ở mục 4 thuộc thí nghiệm chẩn đoán ban đầu. [Bảng so sánh hiện tại](MACRO_F1_METHOD_BACKBONE_COMPARISON.md) đã có 54 run dùng head hiệu chỉnh cùng các thí nghiệm RCM và RCM2 trên TDDI. Khi trích kết quả chính, dùng CSV của batch đầy đủ vì điểm từ logit đã lưu trong nghiên cứu head có thể lệch nhẹ do độ chính xác số.

Tài liệu này ghi lại toàn bộ những gì đã làm, kết quả đã có, và file nào chứa bằng chứng cho từng kết luận. Mục đích là để mở lại về sau và dùng làm minh chứng khi viết paper.

---

## 1. Câu hỏi nghiên cứu

Trong bảng lịch sử trên DDINet head-to-tail, Task Arithmetic và TIES đạt Macro-F1 khoảng 0.20, ER đạt 0.52, còn OPCM và MagMax lần lượt đạt 0.004 và 0.217. Nghiên cứu dưới đây kiểm tra vai trò của điểm khởi tạo và cách các lớp cạnh tranh khi dự đoán.

**Mục tiêu:**
1. Giải thích nguyên nhân.
2. Tìm cách sửa head phù hợp, áp dụng công bằng cho mọi method.
3. Làm nền cho một method mới để viết paper.

## 2. Lộ trình

| Giai đoạn | Nội dung | Trạng thái |
|---|---|---|
| 0 | Tìm hiểu repo, phát hiện lỗi base của OPCM | ✅ Xong |
| 1 | Đo đạc: wave 1, gồm 5 run và chẩn đoán | ✅ Xong |
| 1b | Chạy lại 3 run, có lưu logit của task 7 (wave `head_logits`) | ✅ Xong |
| 2 | Sửa head hậu kỳ: τ-norm, logit adjustment (`head_study`) | ✅ Xong |
| 2b | Hiệu chỉnh hậu kỳ phong phú hơn: BiC theo task, bias tối ưu Macro-F1 (`head_calibration`) | ✅ Xong: hậu kỳ đã bão hòa |
| 2c | NCM / prototype / linear probe trên feature (wave `features` + `ncm_study`) | ✅ Xong: head là nút thắt chính |
| 3 | Chạy chính thức với head hiệu chỉnh | Hoàn tất 54/54 run |
| 4 | Mở rộng protocol và backbone | Đủ hai protocol và ba backbone, mới có seed 0 |
| — | Phương pháp mới | Đã có RCM và kết quả RCM2 sơ bộ trên TDDI |

## 3. Các quyết định đã chốt

- **Bảng so sánh chỉ giữ bản task-0 base** của OPCM và MagMax. Bỏ bản paper khởi tạo ngẫu nhiên, vì bản đó không đúng thiết kế (xem mục 4.1). Tạm bỏ qua TIES và harness OUR.
- **Mọi cách sửa head đều áp dụng như nhau** cho CL lẫn merging. Tham số chọn trên **validation (out-of-fold)**, báo cáo **test** một lần duy nhất.
- **Không sửa `src/training/train_cil.py`**, vì file này được hash vào checkpoint contract của CL. `merging_base` được batch đặt trực tiếp.
- **Ổ đĩa hạn chế:** sau mỗi run, batch giữ lại CSV/MD nhỏ rồi xóa thư mục work. Logit và feature được giữ trong ngân sách 5–10 GB.
- **Batch dừng** nếu CIL lệch số trong bảng quá 0.01.

## 4. Kết quả

### 4.1 Giai đoạn 0: OPCM sụp do sai base
- OPCM bản cũ đạt **0.004**, vì nó xuất phát từ θ₀ khởi tạo ngẫu nhiên, sai so với thiết kế gốc của OPCM.
- Sau khi sửa để **expert task 0 làm base** (task 0 không có task vector): OPCM đạt **0.2024**. Áp dụng tương tự cho MagMax.
- Commit: `bf39927 feat: task-0 base for OPCM and MagMax`.

### 4.2 Giai đoạn 1 và 1b: đo đạc
Kết quả hai wave giống hệt nhau, tái tạo đúng bảng, sai lệch khoảng 1e-7.

| Run | CIL test | TIL test | CIL validation | TIL validation |
|---|---|---|---|---|
| ER | 0.5211 | 0.7108 | 0.4503 | 0.6440 |
| EWC | 0.2233 | — | — | — |
| TA | 0.2020 | — | — | — |
| OPCM-task0 | 0.2024 | 0.8647 | 0.2040 | 0.7827 |
| MagMax-task0 | **0.2762** (số mới) | 0.8705 | 0.2511 | 0.7718 |

**Expert ladder (test, task 7)**, với a = expert + task ID, b = merged + task ID, c = expert không task ID, d = merged không task ID:

| Run | a | b | c | d |
|---|---|---|---|---|
| OPCM-task0 | 0.9765 | 0.8647 | 0.4329 | 0.2024 |
| MagMax-task0 | 0.9795 | 0.8705 | 0.4508 | 0.2762 |

**Nhận xét:**
1. **Backbone và quá trình train không phải nút thắt.** Với task-0 base, task vector nhỏ và gần trực giao. Khi biết task ID, merging còn hơn ER: TIL 0.87 so với 0.71.
2. **Mất mát lớn nhất đến từ việc các head cạnh tranh nhau** khi không có task ID (a→c ≈ 0.54). Mất mát do merge trọng số (a→b) chỉ khoảng 0.10 trên test và 0.20 trên validation.
3. **Task 0 lấn át.** Tỷ lệ mẫu thật thuộc task 0 là 95%. ER dự đoán 94% mẫu vào task 0, OPCM 99.9%, MagMax 97.8%. Khi đoán sai, merging chọn task 0 trong khoảng 99% trường hợp (`rival_task_0_share`).
4. **Norm của hàng head:** task 0 khoảng 3, còn task 3–7 vẫn ở mức khởi tạo (≈ 0.577) ở **mọi** method, kể cả ER. Bias không đáng kể.
5. **ER cũng không học được tail:** F1 của lớp mới ở task 7 chỉ ≈ 0.001.
6. **Cân bằng head chỉ theo norm thì không ổn định** giữa validation và test, và còn làm CL tệ hơn.

**Phân bố lớp và mẫu:**

| Task | Số lớp | Mẫu test mỗi lớp |
|---|---|---|
| 0 | 38 | ≈ 4340 |
| 1 | 20 | ≈ 235 |
| 2 | 20 | ≈ 111 |
| 3 | 20 | ≈ 52 |
| 4 | 20 | ≈ 21 |
| 5 | 20 | ≈ 9 |
| 6 | 20 | ≈ 5 |
| 7 | 20 | ≈ 2 |

Task 4–7 là 80 trên 178 lớp, tức khoảng **45% trọng số Macro-F1**.

### 4.3 Giai đoạn 2: sửa head hậu kỳ (`head_study`)
Tham số chọn trên validation, báo cáo test:

| Method | Baseline | τ-norm | Logit adjust | Task-prior adjust | τ-norm + LA |
|---|---|---|---|---|---|
| ER | 0.5211 | 0.5211 (τ=0) | 0.5211 (τ=0) | 0.5211 (τ=0) | **0.5211** (τ=0) |
| OPCM-task0 | 0.2024 | 0.3606 (τ=0.75) | 0.2519 | 0.2500 | **0.4212** (τn=0.6, τa=0.2) |
| MagMax-task0 | 0.2762 | 0.3306 | **0.3855** (τ=0.35) | 0.3741 | 0.3806 |

**Nhận xét:**
1. **Head của ER vốn đã được hiệu chỉnh tốt:** validation luôn chọn τ = 0.
2. **Merging được cứu nhiều:** OPCM gấp đôi, MagMax +0.11. Điều này khẳng định nguyên nhân chính là thang logit lệch giữa các task.
3. **Quy tắc đề xuất:** `tau_norm + logit_adjust`, chọn tham số trên validation, áp dụng cho mọi method. Cách này bao gồm cả hai cách riêng lẻ.
4. **Giới hạn:** merging vẫn thua ER (cách 0.10–0.14). **Task 5–7 vẫn gần 0** ở mọi method.
5. **Độ nhạy theo τ (cần ghi trong paper):** đỉnh hẹp. Ví dụ OPCM với τ-norm: τ = 0.75 cho 0.36, τ = 1.5 chỉ còn 0.16. Vì vậy bắt buộc chọn τ trên validation.

### 4.4 Giai đoạn 2b: hiệu chỉnh phong phú hơn (đang chạy)
Mục đích: kiểm tra xem sửa head hậu kỳ đã bão hòa chưa. So sánh 5 cách: baseline, τ-norm + LA, `task_affine_nll` (kiểu BiC, 14 tham số), `task_bias_f1` (7 tham số), `class_bias_f1` (178 tham số, mức trần).
- `cv_validation_cil`: điểm trung thực (fit trên 2 fold, đo trên fold thứ 3).
- `overfit_gap`: độ overfit.

**Cách đọc kết quả:** nếu các cách mới chỉ hơn ≤ 0.02 so với τ-norm + LA, coi như sửa hậu kỳ đã bão hòa.

**Kết quả (test; `cv` = điểm validation trung thực):**

| Run | Baseline | τ-norm + LA | BiC (`task_affine_nll`) | `task_bias_f1` | `class_bias_f1` |
|---|---|---|---|---|---|
| ER: cv | 0.4503 | 0.4491 | 0.3895 | 0.4530 | 0.4546 (gap 0.048) |
| ER: test | 0.5211 | 0.5211 | 0.4476 | 0.5276 | 0.5435 |
| OPCM-task0: cv | 0.2040 | **0.3285** | 0.2685 | 0.3055 | 0.3213 (gap 0.043) |
| OPCM-task0: test | 0.2024 | **0.4212** | 0.3736 | 0.3507 | 0.4236 |
| MagMax-task0: cv | 0.2510 | 0.3122 | 0.2672 | **0.3127** | 0.3051 (gap 0.058) |
| MagMax-task0: test | 0.2762 | 0.3806 | 0.3586 | 0.3906 | 0.4252 |

**Nhận xét:**
1. **Sửa hậu kỳ đã bão hòa.** Trên điểm trung thực (cv), không cách nào hơn τ-norm + LA quá 0.005.
2. **`class_bias_f1` overfit rõ:** gap 0.04–0.06. Điểm test cao của nó (ví dụ MagMax 0.4252) không được validation trung thực ủng hộ, nên **không dùng**.
3. **BiC theo task (`task_affine_nll`, fit bằng NLL) tệ hơn ở mọi run**, vì mục tiêu NLL không khớp với Macro-F1.
4. **Chốt quy tắc hậu kỳ:** τ-norm + logit adjustment, chọn trên validation.
5. **F1 của tail (task 4–7) sau hậu kỳ chỉ đạt 0.08–0.15.** Hậu kỳ không cứu được tail.

### 4.5 Giai đoạn 2c: NCM / feature (đã hoàn tất)
Mục đích: tail hỏng do **head** hay do **feature**? Merging có làm hỏng representation không?

So sánh trên cùng feature: `learned_head`, `ncm_cosine`, `ncm_centered`, `imprinted_tail`, `linear_probe_balanced`. Các bản oracle dùng dữ liệu train của mọi task, nên chỉ dùng cho **phần phân tích** của paper, không đưa vào bảng chính.

**Kiểm tra độ tin cậy:** đạt. Logit dựng lại từ feature lệch tối đa 2.5e-5. Head gốc chạy trên feature cho đúng CIL của run, lệch ≤ 5.5e-5.

**Kết quả (test, cùng feature, chỉ thay classifier; tail = F1 trung bình task 4–7):**

| Run | Head gốc: CIL / tail | NCM cosine: CIL / tail | Linear probe cân bằng: CIL / tail | TIL của probe |
|---|---|---|---|---|
| ER | 0.5212 / 0.137 | 0.5312 / 0.226 | **0.6173 / 0.348** | 0.970 |
| OPCM-task0 | 0.2024 / 0.000 | 0.4681 / 0.186 | **0.5104 / 0.262** | 0.977 |
| MagMax-task0 | 0.2762 / 0.004 | 0.4115 / 0.119 | **0.5226 / 0.247** | 0.969 |

**F1 test theo task của linear probe (oracle):**

| Run | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 |
|---|---|---|---|---|---|---|---|---|
| ER | 0.944 | 0.905 | 0.836 | 0.566 | 0.444 | 0.464 | 0.258 | 0.228 |
| OPCM-task0 | 0.943 | 0.702 | 0.596 | 0.407 | 0.349 | 0.324 | 0.186 | 0.188 |
| MagMax-task0 | 0.931 | 0.769 | 0.633 | 0.493 | 0.356 | 0.304 | 0.180 | 0.148 |

`imprinted_tail` chọn đúng biên của lưới (γ = 0.25, nhỏ nhất), nên kết quả của nó chưa kết luận được. Bỏ qua trong phân tích.

**Nhận xét:**
1. **Head là nút thắt chính, ở mọi method.** Giữ nguyên feature, chỉ thay head: OPCM 0.20 → 0.51, MagMax 0.28 → 0.52, ER 0.52 → 0.62. Tail đi từ gần 0 lên 0.25–0.35.
2. **Backbone đã merge, khi có head tốt, đạt ngang ER hiện tại** (0.51–0.52 so với 0.52). Đây là cơ hội cho method mới: một head **hợp lệ** đủ tốt cho merging.
3. **Merging có làm mất một phần representation, nhưng là yếu tố thứ yếu.** Với cùng probe oracle, ER đạt 0.617, còn backbone merge đạt 0.51–0.52 (kém khoảng 0.10). Phần kém tập trung ở task 1–3 (kém 0.13–0.24).
4. **Phân rã khoảng cách ER − OPCM (0.32):** khoảng 0.21 do head, khoảng 0.11 do representation. Cách tính: tính khoảng cách ở mức head gốc và ở mức probe oracle, rồi lấy hiệu.
5. **Task 6–7 vẫn chỉ đạt khoảng 0.15–0.26, kể cả với oracle.** Với 2–5 mẫu mỗi lớp, tail bị giới hạn một phần bởi chính dữ liệu và feature.

## 5. Bằng chứng: file kết quả

### File ZIP đã tải về máy local (thư mục Downloads; **cần giữ lại**)

| File | Nội dung | Dùng làm bằng chứng cho |
|---|---|---|
| `our_..._metrics_review.zip` | Run OUR cũ; OPCM-task0 0.2024 | Mục 4.1 |
| `diagnostic_wave1_ddinet_head_to_tail_seed0_review.zip` | Wave 1, 5 run | Mục 4.2 (EWC, TA, ladder, geometry) |
| `diagnostic_head_logits_ddinet_head_to_tail_seed0_review.zip` | Wave 1b, 3 run | Mục 4.2 (tỷ lệ dự đoán theo task, norm head, ladder) |
| `head_study_review.zip` | Giai đoạn 2 | Mục 4.3 (`selected.csv`, `curves.csv`: đường cong τ cho hình vẽ) |
| `head_calibration_review.zip` | Giai đoạn 2b | Mục 4.4 |
| `diagnostic_features_ddinet_head_to_tail_seed0_review.zip` | Giai đoạn 2c: tái tạo điểm, NCM, probe | Mục 4.5 (`results/<run>/ncm_selected.csv`, `ncm_task_f1.csv`) |

### Dữ liệu lớn trên server (không có trong ZIP)
- Logit của task 7: `outputs/diagnostic_head_logits_ddinet_head_to_tail_seed0/results/<run>/head_logits/`
- Feature: `outputs/diagnostic_features_ddinet_head_to_tail_seed0/results/<run>/features/` (khoảng 2 GB)

Hai thư mục này cho phép chạy lại hoặc thử biến thể mới **mà không phải train lại**.

## 6. Code và lệnh chạy

| Thành phần | File | Lệnh trên server |
|---|---|---|
| Chẩn đoán một run | `src/eval/diagnose_run.py` (`--keep-logits`, `--keep-features`) | Batch tự gọi |
| Batch train → chẩn đoán → dọn dẹp | `src/training/diagnostic_batch.py`, `scripts/run_diagnostic_batch.sh` | `CIL_DIAGNOSTIC_WAVE=<wave> bash scripts/run_diagnostic_batch.sh check / start / status / follow / resume / stop` |
| Giai đoạn 2 | `src/eval/head_study.py` | `python -m src.eval.head_study` |
| Giai đoạn 2b | `src/eval/head_calibration.py` | `python -m src.eval.head_calibration [--runs ...] [--out ...]` |
| Giai đoạn 2c | `src/eval/ncm_study.py` | Tự chạy trong wave `features`. Chạy lại: `python -m src.eval.ncm_study outputs/diagnostic_features_ddinet_head_to_tail_seed0` |

Các wave hiện có: `wave1`, `head_logits`, `features`. Wave mặc định của script là `features`.

**Commit liên quan:**

| Commit | Nội dung |
|---|---|
| `bf39927` | Task-0 base cho OPCM và MagMax |
| `ca83afb` | Chẩn đoán CL và validation |
| `40962f8` | Batch chẩn đoán |
| `327cc6a` | Lưu logit (wave `head_logits`) |
| `df0c27b` | `head_study` |
| `ffa47c7` | `head_calibration` |
| `02e3853` | Lưu feature và `ncm_study` |

## 7. Hạn chế cần ghi nhớ khi viết paper
- **Mới có 1 seed.** Mọi kết luận hiện là định hướng; cần thêm seed ở giai đoạn 4.
- **Lớp đuôi chỉ có khoảng 2–9 mẫu test mỗi lớp**, nên F1 của tail dao động mạnh.
- **Độ nhạy theo τ:** đỉnh hẹp, bắt buộc chọn trên validation.
- **NCM, linear probe và TIL là oracle:** chỉ dùng trong phần phân tích, không đưa vào bảng so sánh chính.

## 8. Hướng tiếp theo

Trên DDINet head-to-tail, batch chính ghi nhận OPCM-task0 từ 0.202449 lên 0.421268 và MagMax-task0 từ 0.276163 lên 0.380694 sau hiệu chỉnh. ER đạt 0.521134 ở cả hai cách tính. Việc dựng lại head từ bộ nhớ nhỏ cùng ngân sách với ER vẫn là một câu hỏi mở. Các phép thử đang được chuẩn bị cho nhánh model merging nằm trong [runbook RCM](RCM_NEXT_RUNBOOK.md).
