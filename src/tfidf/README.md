# Baseline TF-IDF + LR/SVM

**Chủ thư mục:** B

Mỗi khía cạnh một classifier 4 lớp (positive/negative/neutral/none), cả 10 classifier dùng chung một ma trận TF-IDF. Tập phát triển chỉ dùng để chọn cấu hình; lệnh cuối fit lại trên `train + val` và sinh `pred_tfidf_test.csv` để báo cáo.

## File

| File | Nội dung |
|---|---|
| `text.py` | Chọn cách tiền xử lý theo `normalize:` trong config: `none` (text gốc) hoặc `prep` (gọi `preprocess_text` trong `src/preprocessing`) |
| `model.py` | `TfidfABSA(cfg)`: `fit(texts, gold_df)`, `predict(texts)`, `save`/`load` (joblib) |
| `configs.yaml` | Các cấu hình có tên (vectorizer, classifier, C, class_weight, normalize) |
| `train.py` | CLI: fit trên train cho val; fit trên train + val cho test, ghi file pred và in thời gian train/suy luận |
| `run_experiments.py` | Chạy nhiều cấu hình trên val, chấm bằng `evaluate.compute_metrics`, ghi `results/tfidf_experiments.csv` và in bảng markdown |
| `DEMO.md` | Hướng dẫn load model và gọi `predict` cho API/demo |
| `EXPERIMENTS.md` | Bảng so sánh các cấu hình, kiểm tra nhiễu bằng bootstrap, nhận xét, cấu hình được chọn |

## Cách chạy (từ gốc repo)

```bash
python -m src.tfidf.train --config combo_prep --split test --name tfidf
python evaluate.py --gold data/processed/gold_test.csv --pred predictions/pred_tfidf_test.csv --name tfidf_test
```

So sánh mọi cấu hình trên val (khoảng 1–2 phút):

```bash
python -m src.tfidf.run_experiments                        # tất cả cấu hình
python -m src.tfidf.run_experiments --configs default svm  # vài cấu hình
```

Các cấu hình được chọn ở tập phát triển không tạo số liệu báo cáo. Sau khi chốt cấu hình, `--split test` fit lại trên `train + val`, sinh prediction test một lần và chỉ file này được đưa vào `evaluate.py` cho báo cáo.

## Cấu hình đã chốt

Baseline mặc định: word n-gram (1,2), `min_df=2`, `sublinear_tf`, Logistic Regression `C=1`, `class_weight=balanced`, text gốc.

**Cấu hình đã chốt là `combo_prep`**: word (1,3), giữ token 1 ký tự, tiền xử lý chung, LR `C=10`. Metric chính thức phải đọc từ `results/summary.csv` với `gold_test.csv` và `pred_tfidf_test.csv`; không copy metric của tập phát triển vào báo cáo.

Model đã train (`.joblib`) lưu vào `models/tfidf/` (bị ignore), KHÔNG lưu trong `src/`. Nếu cần chia sẻ: đẩy lên HF Hub (repo riêng trong organization của nhóm), ghim theo tag.

Muốn sửa thư mục này mà không phải chủ: mở PR và cần chủ thư mục đồng ý.
