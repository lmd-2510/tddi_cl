# So sánh Macro-F1 theo method và backbone

Metric là **Final Macro-F1 của offline ensemble ba member tại task 7**, trên toàn bộ test của 178 lớp, coverage 100%. Các run dùng protocol Head-to-Tail, experiment seed `0`, fold seed `42`.

| Method | TDDI | DDINet | MFP-Siamese |
| --- | ---: | ---: | ---: |
| EWC | 0.377209 | 0.223290 | 0.409632 |
| A-GEM | 0.388085 | 0.256433 | 0.431913 |
| ER | **0.500563** | **0.521134** | **0.653147** |
| IDER | 0.376521 | 0.301342 | 0.400303 |
| UPCL | 0.219061 | 0.284112 | 0.332705 |
| Task Arithmetic | 0.208722 | 0.202022 | 0.339694 |
| TIES | 0.231388 | 0.203080 | 0.310899 |
| OPCM | 0.082172 | 0.003996 | 0.012269 |
| MagMax | 0.132647 | 0.217054 | 0.298611 |

- In đậm giá trị cao nhất trong mỗi cột backbone.
- UPCL–DDINet dùng hidden cuối 256 chiều. Các run DDINet còn lại dùng hidden cuối 128 chiều.
- Nguồn số liệu và cấu hình từng run nằm trong [bảng tổng hợp experiments](EXPERIMENT_METRICS_SUMMARY.md).

## Nguồn bổ sung cho MFP-Siamese

- EWC dùng run `ewc_mfp_head_to_tail_fixed_head_full_seed0_20261114T172240Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- A-GEM dùng run `agem_mfp_head_to_tail_fixed_head_full_seed0_20261112T002627Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- UPCL dùng run `upcl_mfp_head_to_tail_fixed_head_full_seed0_20261114T193238Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- IDER dùng run `ider_mfp_head_to_tail_fixed_head_full_seed0_20261114T224334Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- Task Arithmetic dùng run `task_arithmetic_mfp_head_to_tail_fixed_head_full_seed0_20261115T004535Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- TIES dùng run `ties_mfp_head_to_tail_fixed_head_full_seed0_20261115T054307Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- OPCM dùng run `opcm_mfp_head_to_tail_fixed_head_full_seed0_20261115T074806Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- MagMax dùng run `magmax_mfp_head_to_tail_fixed_head_full_seed0_20261115T065049Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- EWC, A-GEM, UPCL và IDER lấy cột `full_macro_f1`, hàng `task_id=7` trong `final_results/ensemble3_ordered_paper_table.csv` của từng ZIP. Task Arithmetic, TIES, OPCM và MagMax lấy `final_macro_f1` trong `ensemble_summary.json`, với `final_task=7` và ba member `[0, 1, 2]`. Các giá trị được làm tròn sáu chữ số thập phân.
