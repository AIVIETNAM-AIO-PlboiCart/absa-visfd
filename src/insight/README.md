# Phân tích insight

**Chủ thư mục:** B

Trả lời nhiệm vụ 8 của đề: khía cạnh nào kéo số sao xuống, và review điểm cao nhưng vẫn có phàn nàn. Thêm báo cáo tỷ lệ khen/chê theo khía cạnh ("mức hệ thống", mục 4 của đề). Dữ liệu: nhãn gold **train + val**. Không dùng test.

## File

| File | Nội dung |
|---|---|
| `analysis.py` | Logic thuần pandas/sklearn, không vẽ (bảng dưới) |
| `FINDINGS.md` | Các phát hiện chính kèm số liệu, dùng cho báo cáo |
| `notebooks/insight.ipynb` | Gọi các hàm trong `analysis.py`, vẽ 6 biểu đồ, lưu ra `results/insight/*.png` (không commit) |
| `tests/test_insight.py` | Test bằng DataFrame giả |

| Hàm | Trả về |
|---|---|
| `load_gold(splits)` | Gộp `gold_<split>.csv` (mặc định train + val), `n_star` là số nguyên |
| `aspect_report(df)` | Mỗi khía cạnh: số lần nhắc, % review có nhắc, số và % khen/chê/trung tính |
| `star_by_aspect_sentiment(df)` | Sao trung bình theo khía cạnh × cảm xúc, `delta_neg = mean(chê) − mean(không nhắc)` |
| `star_regression(df, n_boot, seed)` | Hồi quy tuyến tính `n_star ~` 30 biến 0/1. Trả về (bảng hệ số, KTC 95% bootstrap, tần suất, `impact`; R²) |
| `high_star_complaints(df, min_star=4)` | Review ≥ `min_star` có ít nhất một khía cạnh negative, kèm cột `neg_aspects` |
| `complaint_summary(df, min_star=4)` | Số review điểm cao, số và % có phàn nàn, khía cạnh bị chê nhiều nhất |
| `low_star_all_positive(df, max_star=2)` | Review 1–2★ mà toàn khen (nghi nhiễu nhãn) |
| `compare_gold_pred(gold, pred, min_star=4)` | Chạy `complaint_summary` trên gold và trên dự đoán. Precision/recall của cờ "điểm cao có phàn nàn" |

## Cách chạy (từ gốc repo)

```bash
pytest tests/test_insight.py
jupyter notebook notebooks/insight.ipynb   # Run All; hình ra results/insight/
```

Bước so sánh với dự đoán cần `predictions/pred_tfidf_val.csv`, sinh bằng `python -m src.tfidf.train --config combo_prep --split val --name tfidf`.

Xóa output notebook trước khi commit. Muốn sửa thư mục này mà không phải chủ: mở PR và cần chủ thư mục đồng ý.
