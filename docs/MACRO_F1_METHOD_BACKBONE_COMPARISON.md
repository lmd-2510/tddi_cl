# So sánh Macro-F1 theo method và backbone

Metric là **Final Macro-F1 của offline ensemble ba member tại task 7**, trên toàn bộ test của 178 lớp, coverage 100%. Các run dùng experiment seed `0`, fold seed `42`.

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

- In đậm giá trị cao nhất trong mỗi cột backbone của từng protocol.
- UPCL–DDINet dùng hidden cuối 256 chiều. Các run DDINet còn lại dùng hidden cuối 128 chiều.
- Nguồn số liệu và cấu hình các run Head-to-Tail nằm trong [bảng tổng hợp experiments](EXPERIMENT_METRICS_SUMMARY.md).
- Nguồn số liệu Shuffled là file `MACRO_F1_COMPARISON.md` xuất từ batch `shuffled_27_seed0` do người dùng cung cấp, gồm đủ 27 kết quả.

## Nguồn bổ sung cho MFP-Siamese trong Head-to-Tail

- EWC dùng run `ewc_mfp_head_to_tail_fixed_head_full_seed0_20261114T172240Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- A-GEM dùng run `agem_mfp_head_to_tail_fixed_head_full_seed0_20261112T002627Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- UPCL dùng run `upcl_mfp_head_to_tail_fixed_head_full_seed0_20261114T193238Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- IDER dùng run `ider_mfp_head_to_tail_fixed_head_full_seed0_20261114T224334Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- Task Arithmetic dùng run `task_arithmetic_mfp_head_to_tail_fixed_head_full_seed0_20261115T004535Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- TIES dùng run `ties_mfp_head_to_tail_fixed_head_full_seed0_20261115T054307Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- OPCM dùng run `opcm_mfp_head_to_tail_fixed_head_full_seed0_20261115T074806Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- MagMax dùng run `magmax_mfp_head_to_tail_fixed_head_full_seed0_20261115T065049Z`, từ ZIP cùng tên có hậu tố `_metrics_review.zip`.
- EWC, A-GEM, UPCL và IDER lấy cột `full_macro_f1`, hàng `task_id=7` trong `final_results/ensemble3_ordered_paper_table.csv` của từng ZIP. Task Arithmetic, TIES, OPCM và MagMax lấy `final_macro_f1` trong `ensemble_summary.json`, với `final_task=7` và ba member `[0, 1, 2]`. Các giá trị được làm tròn sáu chữ số thập phân.
