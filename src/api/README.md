# API (FastAPI)

**Chủ thư mục:** D

Nạp checkpoint BamiBERT ABSA tốt nhất; runtime ưu tiên artifact final/local, nếu thiếu mới tải model tương ứng từ HF Hub theo `hf_model_repo` + `hf_model_revision` trong `configs/paths.yaml`. Backbone/tokenizer là `Qualcomm-AI-Research/BamiBERT`, còn tiền xử lý dùng `src/preprocessing/`. Cách tải model: [`docs/huggingface.md`](../../docs/huggingface.md) mục 6.

## File

| File | Nội dung |
|---|---|
| `inference.py` | `load_bamibert(...)`, `load_all_bamibert(...)`, `load_tfidf(path)`, `analyze(text, bert, tfidf=...)`, `predict_many(texts, method, bert, tfidf)`, `aspect_summary(rows)`. Chỉ gọi lại code của A (`src.preprocessing`, `src.rule_based`), B (`src.tfidf`) và C (`src.bamibert`), không viết lại luật hay model |
| `main.py` | App FastAPI |
| `../../tests/test_api.py` | Test bằng checkpoint giả cỡ nhỏ (không cần mạng, không cần model thật) |

## Chạy

```bash
# Mặc định nạp cả M1, M3, M6, BiLSTM: ưu tiên models/<run>_final/final_model.pt,
# rồi models/<run>/best_model.pt, thiếu mới tải model đó từ HF Hub
uvicorn src.api.main:app --port 8000
# Chỉ một vài model, chỉ dùng checkpoint local
ABSA_DEMO_MODELS=m1,m3,m6 ABSA_DEMO_SOURCE=local uvicorn src.api.main:app --port 8000
# Không dùng BamiBERT
ABSA_DEMO_NO_BERT=1 uvicorn src.api.main:app --port 8000
# TF-IDF: mặc định đọc models/tfidf/model_tfidf.joblib, đổi bằng ABSA_DEMO_TFIDF=<đường dẫn>
```

Windows PowerShell: `$env:ABSA_DEMO_MODELS="m1,m3,m6"; uvicorn src.api.main:app --port 8000`. Có thể đặt các biến này trong `.env`.

Tài liệu tương tác: http://localhost:8000/docs. Model chỉ nạp ở request đầu tiên; model nào nạp lỗi thì các phương pháp khác vẫn chạy và lỗi hiện ở `/health`.

## Endpoint

| Method | Đường dẫn | Body | Trả về |
|---|---|---|---|
| GET | `/health` | | các model đã nạp, lỗi nạp từng model (nếu có) |
| GET | `/labels` | | danh sách khía cạnh, tên tiếng Việt |
| POST | `/predict` | `{"text": "...", "method": "all"}` (`all` / `rule_based` / `tfidf` / `bamibert` = mọi model của C / `m1` / `m3` / `m6` / `bilstm`) | `text_norm` + mỗi phương pháp: `labels`, `pairs`, `latency_ms`; BamiBERT có thêm `probs`, M6 có `evidence` |
| POST | `/predict/batch` | `{"texts": [...], "method": "m6"}` (`rule_based` / `tfidf` / `m1` / `m3` / `m6` / `bilstm`) | kết quả từng bình luận + `summary` khen/chê theo khía cạnh |

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"text": "Máy chạy mượt, pin trâu nhưng camera chụp đêm tệ, giá hơi chát"}'
```

Muốn sửa thư mục này mà không phải chủ: mở PR và cần chủ thư mục đồng ý.
