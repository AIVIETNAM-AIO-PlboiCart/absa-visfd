# Thử nghiệm cấu hình TF-IDF (Task 2)

Mọi số liệu đo trên **val** (1112 bình luận, tập `dev` gốc). Model train trên train (7786). Không dùng test.
Chạy lại: `python -m src.tfidf.run_experiments` (kết quả đầy đủ, kèm Joint F1 từng khía cạnh: `results/tfidf_experiments.csv`).
Định nghĩa cấu hình: `src/tfidf/configs.yaml`. Thời gian đo trên CPU laptop, `ms_per_review` tính theo batch.

## Cách làm

1. **Đợt 2a:** mỗi cấu hình chỉ đổi **một** yếu tố so với `default` (word (1,2), `min_df=2`, `sublinear_tf`, LR `C=1`, `balanced`, text gốc). Nhờ vậy chênh lệch metric có thể quy cho đúng yếu tố đó.
2. **Đợt 2b (có/không tiền xử lý, theo yêu cầu đề bài):** `prep` dùng `preprocess_text` của module tiền xử lý chung (`src/preprocessing`), gồm teencode, dấu thanh và ký tự lặp. Đã chạy lại sau khi module này merge vào `dev` (2026-12-05): gold không đổi, mọi số liệu giữ nguyên.
3. **Đợt 2c:** ghép các yếu tố có ích ở 2a và 2b, rồi quét thêm C ∈ {3, 10, 30} cho LR và C ∈ {0.3, 1} cho SVM (30 tổ hợp, chạy ngoài `configs.yaml`). Giữ lại cấu hình tốt nhất `combo_prep`, cùng cấu hình đối chứng `combo_none` (giống hệt `combo_prep` nhưng dùng text gốc) để so **có/không tiền xử lý** trên cùng một cấu hình mạnh.
4. **Kiểm tra nhiễu:** dùng paired bootstrap trên val (2000 lần lấy mẫu lại 1112 bình luận) để xem chênh lệch giữa hai cấu hình có lớn hơn nhiễu hay không.

## Bảng kết quả (sắp theo Joint F1 micro)

| config | thay đổi so với default | Joint micro | Joint macro | Aspect micro | Sent. acc | Sent. macro-F1 | #features | train (s) | ms/bình luận |
|---|---|---|---|---|---|---|---|---|---|
| **combo_prep** | word (1,3) + tok1 + tiền xử lý + C=10 | **0.7620** | 0.6975 | 0.8671 | 0.8788 | 0.7940 | 56378 | 9.2 | 0.124 |
| combo_none | word (1,3) + tok1 + C=10, text gốc | 0.7523 | 0.6876 | 0.8608 | 0.8740 | 0.7894 | 57465 | 8.9 | 0.032 |
| lr_c10 | C=10 | 0.7505 | 0.6943 | 0.8645 | 0.8682 | 0.7848 | 30183 | 5.7 | 0.022 |
| svm | LinearSVC | 0.7482 | 0.6838 | 0.8592 | 0.8709 | 0.7847 | 30183 | 1.1 | 0.022 |
| prep | tiền xử lý chung | 0.7308 | 0.6871 | 0.8522 | 0.8575 | 0.7784 | 28831 | 4.6 | 0.109 |
| svm_c01 | LinearSVC, C=0.1 | 0.7300 | 0.6591 | 0.8369 | 0.8723 | 0.7936 | 30183 | 0.8 | 0.022 |
| word13 | word (1,3) | 0.7231 | 0.6696 | 0.8399 | 0.8609 | 0.7821 | 54746 | 6.3 | 0.032 |
| tok1 | giữ token 1 ký tự | 0.7228 | 0.6696 | 0.8439 | 0.8565 | 0.7753 | 31504 | 4.1 | 0.022 |
| word_char | + char_wb (2,5) | 0.7211 | 0.6898 | 0.8556 | 0.8428 | 0.7592 | 65776 | 16.4 | 0.118 |
| default | (baseline Task 1) | 0.7202 | 0.6734 | 0.8440 | 0.8533 | 0.7736 | 30183 | 3.9 | 0.021 |
| mindf1 | min_df=1 | 0.7201 | 0.6754 | 0.8399 | 0.8574 | 0.7770 | 93027 | 7.7 | 0.040 |
| nosublinear | tf thô | 0.7169 | 0.6712 | 0.8435 | 0.8499 | 0.7695 | 30183 | 4.0 | 0.022 |
| nobalance | class_weight=None | 0.7024 | 0.5840 | 0.7971 | 0.8811 | 0.7873 | 30183 | 3.8 | 0.022 |
| word11 | chỉ unigram | 0.6809 | 0.6561 | 0.8355 | 0.8149 | 0.7327 | 3589 | 1.3 | 0.011 |
| char25 | chỉ char_wb (2,5) | 0.6780 | 0.6546 | 0.8337 | 0.8132 | 0.7285 | 35593 | 12.2 | 0.102 |
| lr_c01 | C=0.1 | 0.6481 | 0.6109 | 0.7885 | 0.8220 | 0.7490 | 30183 | 1.7 | 0.023 |

`ms/bình luận` của các cấu hình có tiền xử lý cao hơn vì hàm tiền xử lý chạy nhiều regex trên từng câu. Con số này vẫn chỉ khoảng 0.1 ms, nhỏ hơn BamiBERT và LLM nhiều bậc.

## Joint F1 theo khía cạnh

| Khía cạnh (support val) | default | lr_c10 | combo_none | combo_prep |
|---|---|---|---|---|
| GENERAL (689) | 0.772 | 0.797 | 0.809 | **0.810** |
| PERFORMANCE (582) | 0.703 | 0.724 | 0.726 | **0.736** |
| BATTERY (504) | 0.798 | 0.834 | 0.824 | **0.845** |
| FEATURES (381) | 0.685 | 0.716 | 0.709 | **0.727** |
| CAMERA (296) | 0.708 | 0.735 | **0.744** | 0.732 |
| SER&ACC (290) | 0.694 | 0.731 | 0.733 | **0.738** |
| PRICE (252) | 0.702 | 0.709 | 0.719 | **0.745** |
| DESIGN (187) | 0.668 | **0.738** | 0.725 | 0.722 |
| SCREEN (121) | 0.568 | 0.595 | 0.602 | **0.634** |
| STORAGE (14) | **0.435** | 0.364 | 0.286 | 0.286 |

## Kiểm tra nhiễu: chênh lệch có thật không?

Paired bootstrap so sánh Joint F1 micro. Hai cấu hình được chấm trên cùng các mẫu lấy lại. Script nằm ngoài repo; chạy lại thì dùng `fit_predict` và `compute_metrics`.

| So sánh | Chênh lệch | KTC 95% | Kết luận |
|---|---|---|---|
| combo_prep − default | +0.0418 | [+0.033, +0.051] | chắc chắn tốt hơn |
| combo_prep − lr_c10 | +0.0115 | [+0.004, +0.019] | tốt hơn |
| combo_prep − combo_none | +0.0097 | [+0.003, +0.016] | **có tiền xử lý tốt hơn không tiền xử lý** |
| prep − default | +0.0106 | [+0.004, +0.017] | tiền xử lý giúp cả trên cấu hình mặc định |
| combo_none − lr_c10 | +0.0018 | [−0.004, +0.008] | **chưa phân biệt được** (trigram + tok1 không giúp rõ) |
| lr_c10 − svm | +0.0023 | [−0.005, +0.009] | **chưa phân biệt được** |

Chênh lệch khoảng 0.5 điểm trên 1112 bình luận nằm trong vùng nhiễu. Khi so hai cấu hình, cần xem khoảng tin cậy, không chỉ xem số nào lớn hơn.

## Nhận xét

1. **C là yếu tố tác động mạnh nhất.** C=0.1 giảm 7 điểm, C=10 tăng 3 điểm. Với khoảng 30k đặc trưng thưa, mỗi từ chỉ xuất hiện trong ít câu. Regularization mạnh (C nhỏ) kéo mọi trọng số về 0, nên model bỏ qua các từ hiếm nhưng mang nhiều thông tin (vd. "tụt", "lag"). Tăng tiếp lên C=30 không giúp thêm. SVM với C=1 cho kết quả tương đương LR với C=10 và train nhanh hơn 5 lần, nhưng không cho xác suất.
2. **`class_weight=balanced` cần cho khía cạnh hiếm.** Bỏ balanced thì sentiment accuracy tăng (0.881) vì model đoán `none` nhiều hơn và chỉ đoán khi chắc chắn. Đổi lại, Aspect F1 giảm 5 điểm, Joint macro giảm 9 điểm, và STORAGE về 0. Đây là đánh đổi precision/recall điển hình trên dữ liệu lệch lớp.
3. **N-gram từ quan trọng hơn n-gram ký tự.** Chỉ dùng unigram giảm 4 điểm vì tiếng Việt cắt theo âm tiết, mà "pin trâu" hay "nhanh hết" chỉ có nghĩa khi đi thành cụm. Trigram giúp thêm chút ít. `char_wb` một mình kém hơn (0.678). Ghép thêm char vào word không tăng Joint micro, nhưng tăng Aspect macro (0.812, cao nhất bảng), tức là giúp phát hiện khía cạnh ở các nhóm hiếm. Cái giá là train chậm gấp 4 lần.
4. **Có tiền xử lý tốt hơn không tiền xử lý.** Tiền xử lý thêm 1.1 điểm trên cấu hình mặc định (`prep` so với `default`) và 1.0 điểm trên cấu hình mạnh (`combo_prep` so với `combo_none`), đều có ý nghĩa theo bootstrap. Lý do: bước tiền xử lý thay teencode ("k", "ko" → "không"; "dc" → "được"; "bin" → "pin"), nên các biến thể dồn về một đặc trưng. `tok1` (giữ token 1 ký tự) có tác dụng tương tự: không mất "k" nữa. Khi đã dùng tiền xử lý, "k" đã thành "không" nên `tok1` ít quan trọng hơn.
5. **STORAGE ngược xu hướng.** Val chỉ có 14 mẫu STORAGE, nên mỗi mẫu đúng hay sai làm F1 dao động khoảng 3–4 điểm. C lớn làm model khớp chặt vào 91 mẫu STORAGE trong train và giảm recall trên val. Với khía cạnh hiếm như vậy, con số trên val không đáng tin. Đây là lý do nên báo cả micro (ổn định) lẫn macro (nhạy với khía cạnh hiếm).
6. **`min_df=1` và `sublinear_tf=False` không giúp.** `min_df=1` tăng số đặc trưng gấp 3 (93k) nhưng không tăng F1, vì các n-gram chỉ xuất hiện 1 lần chủ yếu là nhiễu. `sublinear_tf` giúp chút ít: một bình luận lặp "tốt tốt tốt" không nên nặng gấp 3.

## Chưa làm / để sau

- **2.4 Hai tầng** (phát hiện khía cạnh rồi phân loại cảm xúc): chưa làm, là bước tùy chọn.
- **2.6 Đã chốt `combo_prep`**: Joint F1 cao nhất, hơn các cấu hình khác có ý nghĩa thống kê. File `predictions/pred_tfidf_val.csv` và `pred_tfidf_test.csv` sinh bằng `python -m src.tfidf.train --config combo_prep --split {val,test} --name tfidf`. Test **không** tự chấm. Baseline Task 1 giữ ở `pred_tfidf_default_val.csv`.
- Chọn cấu hình trên val qua khoảng 50 lần thử nên Joint F1 0.762 hơi lạc quan so với test. Mức "lạc quan" này nhỏ vì các cấu hình top chỉ chênh nhau dưới 1 điểm.
