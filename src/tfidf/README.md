# Baseline TF-IDF + LR/SVM

**Chủ thư mục:** B

Mỗi khía cạnh một classifier 4 lớp (positive/negative/neutral/none), cả 10 classifier dùng chung một ma trận TF-IDF fit trên train. Ghi lại các cấu hình đã thử. Output: `predictions/pred_tfidf[_<cấu hình>]_val.csv` (tuning), `pred_tfidf_test.csv` (cấu hình tốt nhất, cuối dự án).

## File

| File | Nội dung |
|---|---|
| `text.py` | Chọn cách tiền xử lý theo `normalize:` trong config: `none` (text gốc) hoặc `prep` (gọi `preprocess_text` trong `src/preprocessing`) |
| `model.py` | `TfidfABSA(cfg)`: `fit(texts, gold_df)`, `predict(texts)`, `save`/`load` (joblib) |
| `configs.yaml` | Các cấu hình có tên (vectorizer, classifier, C, class_weight, normalize) |
| `train.py` | CLI: train trên train, dự đoán một split, ghi file pred, in thời gian train và ms/bình luận |
| `run_experiments.py` | Chạy nhiều cấu hình trên val, chấm bằng `evaluate.compute_metrics`, ghi `results/tfidf_experiments.csv` và in bảng markdown |
| `DEMO.md` | Hướng dẫn load model và gọi `predict` cho API/demo |
| `EXPERIMENTS.md` | Bảng so sánh các cấu hình, kiểm tra nhiễu bằng bootstrap, nhận xét, cấu hình được chọn |

## Cách chạy (từ gốc repo)

```bash
python -m src.tfidf.train --config default --split val
python evaluate.py --gold data/processed/gold_val.csv --pred predictions/pred_tfidf_val.csv --name tfidf_val
```

So sánh mọi cấu hình trên val (khoảng 1–2 phút):

```bash
python -m src.tfidf.run_experiments                        # tất cả cấu hình
python -m src.tfidf.run_experiments --configs default svm  # vài cấu hình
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

**Cấu hình đã chốt là `combo_prep`**: word (1,3), giữ token 1 ký tự, tiền xử lý chung, LR `C=10`. Joint F1 micro trên val đạt 0.7620. Cùng cấu hình nhưng không tiền xử lý (`combo_none`) đạt 0.7523. Chi tiết trong `EXPERIMENTS.md`.

File pred: `pred_tfidf_val.csv` và `pred_tfidf_test.csv` = `combo_prep` (cấu hình chính thức). `pred_tfidf_default_val.csv` = baseline Task 1.

Model đã train (`.joblib`) lưu vào `models/tfidf/` (bị ignore), KHÔNG lưu trong `src/`. Nếu cần chia sẻ: đẩy lên HF Hub (repo riêng trong organization của nhóm), ghim theo tag.

Muốn sửa thư mục này mà không phải chủ: mở PR và cần chủ thư mục đồng ý.
