# Baseline TF-IDF + LR/SVM

**Chủ thư mục:** B

Mỗi khía cạnh một classifier 4 lớp (positive/negative/neutral/none), cả 10 classifier dùng chung một ma trận TF-IDF fit trên train. Ghi lại các cấu hình đã thử. Output: `predictions/pred_tfidf[_<cấu hình>]_val.csv` (tuning), `pred_tfidf_test.csv` (cấu hình tốt nhất, cuối dự án).

## File

| File | Nội dung |
|---|---|
| `text.py` | `basic_normalize`: lowercase, NFC, gộp ký tự lặp, bỏ dấu câu (chưa dùng tiền xử lý của A) |
| `model.py` | `TfidfABSA(cfg)`: `fit(texts, gold_df)`, `predict(texts)`, `save`/`load` (joblib) |
| `configs.yaml` | Các cấu hình có tên (vectorizer, classifier, C, class_weight, normalize) |
| `train.py` | CLI: train trên train, dự đoán một split, ghi file pred, in thời gian train và ms/bình luận |

## Cách chạy (từ gốc repo)

```bash
python -m src.tfidf.train --config default --split val
python evaluate.py --gold data/processed/gold_val.csv --pred predictions/pred_tfidf_val.csv --name tfidf_val
```

Cấu hình `default` ghi ra `pred_tfidf_val.csv`, các cấu hình khác ghi ra `pred_tfidf_<config>_val.csv`. **Không chấm test**: file test chỉ sinh một lần bằng `--split test` với cấu hình tốt nhất, Leader chấm.

## Cấu hình `default` và kết quả val

Word n-gram (1,2), `min_df=2`, `sublinear_tf`, Logistic Regression `C=1`, `class_weight=balanced`, text gốc.

| Metric (val, 1112 bình luận) | Micro-F1 | Macro-F1 |
|---|---|---|
| Joint | 0.7202 | 0.6734 |
| Aspect | 0.8440 | 0.7881 |
| Sentiment accuracy | 0.8533 | — |

Train mất khoảng 4s, suy luận khoảng 0.02 ms/bình luận (tính theo batch, chạy CPU). Khía cạnh yếu nhất là STORAGE (Joint F1 0.43, chỉ có 14 mẫu trong val) và SCREEN (0.57).

Model đã train (`.joblib`) lưu vào `models/tfidf/` (bị ignore), KHÔNG lưu trong `src/`. Nếu cần chia sẻ: đẩy lên HF Hub (repo riêng trong organization của nhóm), ghim theo tag.

Muốn sửa thư mục này mà không phải chủ: mở PR và cần chủ thư mục đồng ý.
