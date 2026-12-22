# So sánh Macro-F1 theo method và backbone

Metric là **Final Macro-F1 của offline ensemble ba member tại task 7**, trên toàn bộ test của 178 lớp, coverage 100%. Các run dùng experiment seed `0`, fold seed `42`. Bảng chính là bảng **head mới** (54/54 run): tau-norm + logit adjustment sau huấn luyện, áp lên logit cuối của task 7.

## Bảng chính: head mới (tau-norm + logit adjustment)

<table>
  <thead>
    <tr>
      <th rowspan="2">Method</th>
      <th colspan="3">Head-to-Tail</th>
      <th colspan="3">Shuffled seed 0</th>
    </tr>
    <tr>
      <th>TDDI</th>
      <th>DDINet</th>
      <th>MFP-Siamese</th>
      <th>TDDI</th>
      <th>DDINet</th>
      <th>MFP-Siamese</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>EWC</td>
      <td align="right">0.377209</td>
      <td align="right">0.223509</td>
      <td align="right">0.409632</td>
      <td align="right">0.015721</td>
      <td align="right">0.028476</td>
      <td align="right">0.079360</td>
    </tr>
    <tr>
      <td>A-GEM</td>
      <td align="right">0.387369</td>
      <td align="right">0.256433</td>
      <td align="right">0.431913</td>
      <td align="right">0.201324</td>
      <td align="right">0.063920</td>
      <td align="right">0.094755</td>
    </tr>
    <tr>
      <td>ER</td>
      <td align="right">0.500563</td>
      <td align="right"><strong>0.521134</strong></td>
      <td align="right"><strong>0.653147</strong></td>
      <td align="right"><strong>0.492372</strong></td>
      <td align="right"><strong>0.609275</strong></td>
      <td align="right"><strong>0.675931</strong></td>
    </tr>
    <tr>
      <td>IDER</td>
      <td align="right">0.376521</td>
      <td align="right">0.301342</td>
      <td align="right">0.387734</td>
      <td align="right">0.481552</td>
      <td align="right">0.530032</td>
      <td align="right">0.546832</td>
    </tr>
    <tr>
      <td>UPCL</td>
      <td align="right">0.219061</td>
      <td align="right">0.284112</td>
      <td align="right">0.332705</td>
      <td align="right">0.249742</td>
      <td align="right">0.276062</td>
      <td align="right">0.242002</td>
    </tr>
    <tr>
      <td>Task Arithmetic</td>
      <td align="right">0.501251</td>
      <td align="right">0.382147</td>
      <td align="right">0.495779</td>
      <td align="right">0.018655</td>
      <td align="right">0.003425</td>
      <td align="right">0.029304</td>
    </tr>
    <tr>
      <td>TIES</td>
      <td align="right">0.540206</td>
      <td align="right">0.380170</td>
      <td align="right">0.482579</td>
      <td align="right">0.048721</td>
      <td align="right">0.003245</td>
      <td align="right">0.026392</td>
    </tr>
    <tr>
      <td>OPCM</td>
      <td align="right"><strong>0.590216</strong></td>
      <td align="right">0.421268</td>
      <td align="right">0.517940</td>
      <td align="right">0.043281</td>
      <td align="right">0.003315</td>
      <td align="right">0.116915</td>
    </tr>
    <tr>
      <td>MagMax</td>
      <td align="right">0.521785</td>
      <td align="right">0.380694</td>
      <td align="right">0.456251</td>
      <td align="right">0.243413</td>
      <td align="right">0.010137</td>
      <td align="right">0.075186</td>
    </tr>
  </tbody>
</table>

- In đậm giá trị cao nhất trong mỗi cột.
- Head là bước **hậu huấn luyện**, không phải huấn luyện lại. Mọi ô dùng **cùng một quy trình**: lưới `(tau_norm, tau_la)` trong `0..2` bước `0.1`, chọn theo Macro-F1 trên validation out-of-fold; test chỉ báo cáo một lần. **Giá trị τ khác nhau theo từng ô** (27 cặp khác nhau trên 54 ô; 21 ô chọn `(0, 0)` nên head không đổi điểm của chúng). Cặp τ từng ô nằm trong `macro_f1.csv` của batch `full_table_newhead_seed0`.
- OPCM và MagMax dùng **task-0 base** (biến thể không theo paper). Vì vậy điểm raw của hai method này khác bảng cũ ở các ô Head-to-Tail (xem bảng raw bên dưới).
- UPCL dùng nhiệt độ contrastive cố định 0.07, **chưa được tinh chỉnh** (chưa quét trên validation).
- Việc chọn τ đã khóa theo cách hiện tại để so sánh head công bằng giữa các method. Chọn lại siêu tham số trên validation sẽ làm sau.
- UPCL–DDINet dùng hidden cuối 256 chiều. Các run DDINet còn lại dùng hidden cuối 128 chiều.

Đối chiếu ngày 18/12/2026 với `full_table_review.zip` cho thấy cả 54 điểm sau hiệu chỉnh và 54 điểm raw khớp với `macro_f1.csv` khi làm tròn sáu chữ số. Trong cùng 54 run, hiệu chỉnh tăng điểm test ở 31 ô, 21 ô giữ nguyên và 2 ô giảm. ER dẫn đầu 5/6 cột. OPCM dẫn đầu trên TDDI head-to-tail.

## Thí nghiệm bổ sung trên TDDI · RCM và RCM2

Mỗi thí nghiệm chạy cả hai protocol với seed 0, fold seed 42 và cùng quy trình chọn head như bảng chính. Các cột dưới đây là test Macro-F1 ensemble tại task 7. Mỗi nhóm có một nhánh chính tạo model khởi đầu cho task tiếp theo. Ba nhánh phụ dùng chung expert của nhóm để đánh giá tại từng bước. Chỉ nhánh chính truyền trọng số sang bước sau.

| Chuỗi | Nhánh đánh giá | Head-to-tail sau hiệu chỉnh | Shuffled sau hiệu chỉnh | Head-to-tail raw | Shuffled raw |
|---|---|---:|---:|---:|---:|
| RCM | **Chính · covariance** | **0.555855** | **0.311499** | 0.331010 | 0.279898 |
| RCM | Expert hiện tại | 0.538954 | 0.163562 | 0.331798 | 0.163915 |
| RCM | Trung bình 1/(t+1) | 0.535043 | 0.292566 | 0.327723 | 0.261955 |
| RCM | Fisher đường chéo | 0.534804 | 0.293418 | 0.325342 | 0.264505 |
| RCM2¹ | **Chính · proxy + giới hạn bước** | 0.615121 | 0.071212 | 0.200674 | 0.071212 |
| RCM2¹ | Expert hiện tại | 0.606007 | 0.036605 | 0.205866 | 0.036605 |
| RCM2¹ | Trung bình 1/(t+1) | **0.618837** | 0.072176 | 0.201025 | 0.068771 |
| RCM2¹ | Fisher đường chéo | 0.608677 | **0.085145** | 0.200639 | 0.077865 |

In đậm điểm sau hiệu chỉnh cao nhất trong từng chuỗi và protocol. RCM thắng cả ba nhánh phụ ở hai protocol. So với OPCM trên TDDI, RCM thấp hơn 0.034361 ở head-to-tail và cao hơn 0.268218 ở shuffled. RCM2 tăng 0.059266 ở head-to-tail so với RCM, nhưng giảm 0.240286 ở shuffled. Ở head-to-tail, riêng nhánh chính RCM2 tăng từ 0.200674 lên 0.615121 sau hiệu chỉnh head. Cần xét cả điểm raw và nhánh trung bình khi đánh giá đóng góp của thuật toán merge.

¹ **RCM2 là kết quả sơ bộ.** Theo [ghi chú về dữ liệu proxy](RCM_NEXT_RUNBOOK.md), lần chạy đầu dùng bảng descriptor có cả test, trong đó 19 thuốc chỉ xuất hiện ở test. Các descriptor này không có nhãn. Cả bốn nhánh dùng chung chuỗi expert nên đều chịu ảnh hưởng. Cần chạy lại RCM2 với bảng train + validation trước khi dùng làm kết quả chính thức. Để đo riêng tác động của giới hạn bước, hai lần chạy bật và tắt giới hạn cần dùng cùng bảng descriptor.

Nguồn đối chiếu là `rcm_results.csv` và `state.json` trong `rcm_review_full.zip` (RCM, `rcm_tddi_two_runs_v1`) và `rcm_review.zip` (RCM2, `rcm2_proxy_covariance_bounded_step_v1`). Hai ZIP này chưa có kết quả R-OPCM hay Proxy bỏ giới hạn bước.

## Điểm raw (head gốc, chưa áp tau-norm + logit adjustment) của cùng 54 run

<table>
  <thead>
    <tr>
      <th rowspan="2">Method</th>
      <th colspan="3">Head-to-Tail</th>
      <th colspan="3">Shuffled seed 0</th>
    </tr>
    <tr>
      <th>TDDI</th>
      <th>DDINet</th>
      <th>MFP-Siamese</th>
      <th>TDDI</th>
      <th>DDINet</th>
      <th>MFP-Siamese</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>EWC</td>
      <td align="right">0.377209</td>
      <td align="right">0.223290</td>
      <td align="right">0.409632</td>
      <td align="right">0.015363</td>
      <td align="right">0.022178</td>
      <td align="right">0.054280</td>
    </tr>
    <tr>
      <td>A-GEM</td>
      <td align="right">0.388085</td>
      <td align="right">0.256433</td>
      <td align="right">0.431913</td>
      <td align="right">0.189032</td>
      <td align="right">0.057794</td>
      <td align="right">0.094755</td>
    </tr>
    <tr>
      <td>ER</td>
      <td align="right"><strong>0.500563</strong></td>
      <td align="right"><strong>0.521134</strong></td>
      <td align="right"><strong>0.653147</strong></td>
      <td align="right"><strong>0.487344</strong></td>
      <td align="right"><strong>0.609275</strong></td>
      <td align="right"><strong>0.665238</strong></td>
    </tr>
    <tr>
      <td>IDER</td>
      <td align="right">0.376521</td>
      <td align="right">0.301342</td>
      <td align="right">0.400303</td>
      <td align="right">0.481552</td>
      <td align="right">0.530032</td>
      <td align="right">0.546832</td>
    </tr>
    <tr>
      <td>UPCL</td>
      <td align="right">0.219061</td>
      <td align="right">0.284112</td>
      <td align="right">0.332705</td>
      <td align="right">0.235938</td>
      <td align="right">0.276062</td>
      <td align="right">0.242002</td>
    </tr>
    <tr>
      <td>Task Arithmetic</td>
      <td align="right">0.208722</td>
      <td align="right">0.202022</td>
      <td align="right">0.339694</td>
      <td align="right">0.018655</td>
      <td align="right">0.001421</td>
      <td align="right">0.005199</td>
    </tr>
    <tr>
      <td>TIES</td>
      <td align="right">0.231388</td>
      <td align="right">0.203080</td>
      <td align="right">0.310899</td>
      <td align="right">0.048721</td>
      <td align="right">0.002446</td>
      <td align="right">0.006774</td>
    </tr>
    <tr>
      <td>OPCM</td>
      <td align="right">0.211490</td>
      <td align="right">0.202449</td>
      <td align="right">0.300592</td>
      <td align="right">0.034815</td>
      <td align="right">0.002482</td>
      <td align="right">0.011997</td>
    </tr>
    <tr>
      <td>MagMax</td>
      <td align="right">0.287587</td>
      <td align="right">0.276163</td>
      <td align="right">0.356445</td>
      <td align="right">0.242711</td>
      <td align="right">0.001392</td>
      <td align="right">0.007925</td>
    </tr>
  </tbody>
</table>

## Bảng cũ (head gốc; OPCM/MagMax theo base paper)

<table>
  <thead>
    <tr>
      <th rowspan="2">Method</th>
      <th colspan="3">Head-to-Tail</th>
      <th colspan="3">Shuffled seed 0</th>
    </tr>
    <tr>
      <th>TDDI</th>
      <th>DDINet</th>
      <th>MFP-Siamese</th>
      <th>TDDI</th>
      <th>DDINet</th>
      <th>MFP-Siamese</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>EWC</td>
      <td align="right">0.377209</td>
      <td align="right">0.223290</td>
      <td align="right">0.409632</td>
      <td align="right">0.015363</td>
      <td align="right">0.022178</td>
      <td align="right">0.041710</td>
    </tr>
    <tr>
      <td>A-GEM</td>
      <td align="right">0.388085</td>
      <td align="right">0.256433</td>
      <td align="right">0.431913</td>
      <td align="right">0.189032</td>
      <td align="right">0.057794</td>
      <td align="right">0.095649</td>
    </tr>
    <tr>
      <td>ER</td>
      <td align="right"><strong>0.500563</strong></td>
      <td align="right"><strong>0.521134</strong></td>
      <td align="right"><strong>0.653147</strong></td>
      <td align="right"><strong>0.487344</strong></td>
      <td align="right"><strong>0.609275</strong></td>
      <td align="right"><strong>0.673832</strong></td>
    </tr>
    <tr>
      <td>IDER</td>
      <td align="right">0.376521</td>
      <td align="right">0.301342</td>
      <td align="right">0.400303</td>
      <td align="right">0.481552</td>
      <td align="right">0.530032</td>
      <td align="right">0.549570</td>
    </tr>
    <tr>
      <td>UPCL</td>
      <td align="right">0.219061</td>
      <td align="right">0.284112</td>
      <td align="right">0.332705</td>
      <td align="right">0.235938</td>
      <td align="right">0.273834</td>
      <td align="right">0.237323</td>
    </tr>
    <tr>
      <td>Task Arithmetic</td>
      <td align="right">0.208722</td>
      <td align="right">0.202022</td>
      <td align="right">0.339694</td>
      <td align="right">0.018655</td>
      <td align="right">0.001456</td>
      <td align="right">0.003260</td>
    </tr>
    <tr>
      <td>TIES</td>
      <td align="right">0.231388</td>
      <td align="right">0.203080</td>
      <td align="right">0.310899</td>
      <td align="right">0.048721</td>
      <td align="right">0.001916</td>
      <td align="right">0.004906</td>
    </tr>
    <tr>
      <td>OPCM</td>
      <td align="right">0.082172</td>
      <td align="right">0.003996</td>
      <td align="right">0.012269</td>
      <td align="right">0.002054</td>
      <td align="right">0.001392</td>
      <td align="right">0.014910</td>
    </tr>
    <tr>
      <td>MagMax</td>
      <td align="right">0.132647</td>
      <td align="right">0.217054</td>
      <td align="right">0.298611</td>
      <td align="right">0.248607</td>
      <td align="right">0.001394</td>
      <td align="right">0.009006</td>
    </tr>
  </tbody>
</table>

## Nguồn số liệu

- Bảng chính và bảng raw: batch `full_table_newhead_seed0` (`MACRO_F1_NEW_HEAD.md`, `macro_f1.csv`, `frequency_buckets.csv`), 54/54 run.
- Nguồn số liệu và cấu hình các run Head-to-Tail của bảng cũ nằm trong [bảng tổng hợp experiments](EXPERIMENT_METRICS_SUMMARY.md).
- Nguồn số liệu Shuffled của bảng cũ là file `MACRO_F1_COMPARISON.md` xuất từ batch `shuffled_27_seed0`.

## Nguồn bổ sung cho MFP-Siamese trong Head-to-Tail (bảng cũ)

- EWC dùng run `ewc_mfp_head_to_tail_fixed_head_full_seed0_20261114T172240Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- A-GEM dùng run `agem_mfp_head_to_tail_fixed_head_full_seed0_20261112T002627Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- UPCL dùng run `upcl_mfp_head_to_tail_fixed_head_full_seed0_20261114T193238Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- IDER dùng run `ider_mfp_head_to_tail_fixed_head_full_seed0_20261114T224334Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- Task Arithmetic dùng run `task_arithmetic_mfp_head_to_tail_fixed_head_full_seed0_20261115T004535Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- TIES dùng run `ties_mfp_head_to_tail_fixed_head_full_seed0_20261115T054307Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- OPCM dùng run `opcm_mfp_head_to_tail_fixed_head_full_seed0_20261115T074806Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- MagMax dùng run `magmax_mfp_head_to_tail_fixed_head_full_seed0_20261115T065049Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- EWC, A-GEM, UPCL và IDER lấy cột `full_macro_f1`, hàng `task_id=7` trong `final_results/ensemble3_ordered_paper_table.csv` của từng ZIP. Task Arithmetic, TIES, OPCM và MagMax lấy `final_macro_f1` trong `ensemble_summary.json`, với `final_task=7` và ba member `[0, 1, 2]`. Các giá trị được làm tròn sáu chữ số thập phân.
