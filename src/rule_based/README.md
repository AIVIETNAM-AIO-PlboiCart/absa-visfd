# Baseline rule-based

**Chủ thư mục:** A

Từ điển từ khóa khía cạnh + sentiment lexicon + xử lý phủ định đơn giản. Không huấn luyện mô hình, chỉ dùng cột `text`. Output báo cáo: `predictions/pred_rule_test.csv`.

## File

| File | Nội dung |
|---|---|
| `lexicon.yaml` | Từ vựng và tham số. Sửa từ điển không cần sửa code |
| `model.py` | `RuleBasedABSA`: `predict_one(text)`, `predict(texts)` |
| `predict.py` | CLI ghi file pred |
| `analyze.py` | Gợi ý từ cho lexicon: n-gram đặc trưng theo nhãn, chỉ đọc train |

## Dùng trong API/demo

```python
from src.rule_based import predict_text
predict_text("Màn hình đẹp nhưng pin tụt nhanh")   # {'SCREEN': 'positive', ..., 'BATTERY': 'negative', ...}
```

Đầu vào là bình luận **thô** (hàm tự tiền xử lý). Đầu ra có đủ 10 khía cạnh với giá trị `positive/negative/neutral/none`, hiển thị tiếng Việt bằng `ASPECT_VI`, `SENTIMENT_VI` trong `src/common/labels.py`. Chạy thử một câu: `python -m src.rule_based "câu bình luận"`.

## Cách chạy (từ gốc repo)

```bash
python -m src.rule_based.predict --split test
python evaluate.py --gold data/processed/gold_test.csv --pred predictions/pred_rule_test.csv --name rule_test
python -m src.rule_based.analyze --aspect BATTERY --sentiment negative
```

Metric báo cáo chỉ được tính trên `gold_test.csv` và `pred_rule_test.csv`.

## Luật

1. Chuẩn hóa bằng `src.preprocessing.preprocess_text` (cả bình luận lẫn từ trong lexicon).
2. Tách mệnh đề theo dấu câu và `clause_breakers` ("nhưng", "tuy nhiên", ...).
3. Tìm từ khóa khía cạnh: khớp nguyên từ, cụm dài trước. Cụm trong `ignore` ("đánh giá") không tính.
4. Gán mỗi từ cảm xúc cho khía cạnh gần nhất trong mệnh đề:
   - `aspect_sentiment`: nghĩa riêng theo khía cạnh ("giá cao" chê, "cấu hình cao" khen);
   - `sentiment`: từ chung; mệnh đề không nêu khía cạnh thì tính cho GENERAL;
   - `implicit`: cụm luôn thuộc một khía cạnh ("nóng máy");
   - `fallback`: thuộc khía cạnh được nêu, nếu không nêu thì thuộc khía cạnh ghi sẵn ("mượt").
5. Phủ định trong 3 từ đứng trước: khen thành chê, chê thành khen. `not_negation` là ngoại lệ ("không chỉ").
6. Cộng điểm theo khía cạnh: dương → positive, âm → negative, bằng 0 → neutral. Khía cạnh được nhắc mà không có từ cảm xúc lấy nhãn trong `default_sentiment`.

PRICE không nhận từ cảm xúc chung: "tốt trong tầm giá" khen máy, còn giá là trung tính.

## Kết quả trên val (1112 bình luận)

| Phiên bản | Joint F1 micro | Joint F1 macro | Aspect F1 micro | Sentiment macro-F1 |
|---|---|---|---|---|
| Lexicon đầu tiên | 0.6559 | 0.6211 | 0.8322 | 0.6708 |
| **Hiện tại** | **0.6922** | **0.6573** | **0.8447** | **0.7411** |

Từ phiên bản đầu đến hiện tại có ba thay đổi. Mức tăng Joint F1 micro khi áp dụng **riêng từng cái** lên phiên bản đầu:

| Thay đổi | Joint F1 micro |
|---|---|
| PRICE không nhận từ cảm xúc chung | +0.0169 |
| Bỏ "được" khỏi từ khen (quá mơ hồ: "mua được") | +0.0141 |
| "máy đẹp" tính là DESIGN | +0.0041 |

Lexicon chọn tay, dựa trên gợi ý n-gram của train (`analyze.py`) và bổ sung theo hiểu biết chung. Các thay đổi ở bảng trên được chọn theo val, nên điểm val hơi lạc quan.

## Hạn chế

- Câu hỏi, câu kể không có ý kiến vẫn dễ bị gán cảm xúc.
- Khen/chê không nêu khía cạnh luôn tính cho GENERAL, nên GENERAL bị đoán thừa.
- Khía cạnh ngầm ngoài danh sách cụm bị bỏ sót.
- Không xử lý mỉa mai, so sánh với máy khác, và văn bản không dấu.
- Một khía cạnh có cả khen và chê trong một comment: model cộng điểm; tổng dương là positive, âm là negative, hòa là neutral. Đây là chính sách của rule-based, không phải quy tắc chuyển gold.

Muốn sửa thư mục này mà không phải chủ: mở PR và cần chủ thư mục đồng ý.
