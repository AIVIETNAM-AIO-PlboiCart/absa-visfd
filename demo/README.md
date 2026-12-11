# Giao diện demo (Streamlit)

**Chủ thư mục:** D

Demo trình diễn phần của **A** (tiền xử lý, rule-based, dữ liệu), **B** (TF-IDF + Logistic Regression), **C** (BamiBERT BiLSTM/M1/M3/M6) và **D** (LLM zero-shot).
Gọi trực tiếp các hàm trong `src/api/inference.py` (cùng code với API), hiển thị nhãn tiếng Việt bằng `ASPECT_VI` trong `src/common/labels.py`.

## Chạy

Từ gốc repo, sau khi cài `requirements.txt`:

```bash
streamlit run demo/app.py
# mở http://localhost:8501
```

Demo không có menu bên trái: mọi model có sẵn được **tự nạp** và hiện cạnh nhau. Mục **"Trạng thái model"** ở đầu trang (đang thu gọn) cho biết model nào đã nạp, model nào còn thiếu file.

| Model | Đọc từ |
|---|---|
| M1, M3, M6, BiLSTM (C) | `models/bamibert_m1/`, `models/bamibert_m3/`, `models/bamibert_m6/`, `models/bilstm/`, mỗi thư mục có `best_model.pt`, `tokenizer/`, `encoder_config/` do C train. Chưa có checkpoint local nào thì demo tải từ HF Hub theo `hf_model_repo`, `hf_model_revision` trong `configs/paths.yaml` (`HF_TOKEN` trong `.env` nếu repo private) |
| TF-IDF (B) | `models/tfidf/model_tfidf.joblib` |
| LLM zero-shot (D) | Gọi Gemini trực tiếp (cần `pip install google-genai` và `LLM_API_KEY` trong `.env`); kết quả đã chạy sẵn đọc từ `predictions/pred_llm_zeroshot_val.csv` |

Thiếu model nào thì cột đó không hiện, các cột khác vẫn chạy. Thêm/train lại model xong thì tải lại trang (hoặc khởi động lại `streamlit`).

Model TF-IDF (B) đọc từ `models/tfidf/model_tfidf.joblib`. File này không có trên Git; tự sinh (khoảng 10 giây, cần dữ liệu gold):

```bash
python -m src.tfidf.train --config combo_prep --split val --name tfidf
```

Chưa có file thì demo vẫn chạy, chỉ thiếu cột TF-IDF.

## LLM zero-shot (D)

- Tab 1: cột LLM tự hiện trong bảng (mỗi bình luận mới mất vài giây và một lượt gọi API; hỏi lại cùng câu thì dùng kết quả đã lưu). Bình luận thuộc 100 câu val của tập con LLM thì cột LLM hiện sẵn từ file (dấu *). Mục "Câu trả lời thô của LLM" cho xem JSON model trả về.
- Tab 2: chạy LLM trực tiếp khi có tối đa 20 bình luận.
- Tab 3: `pred_llm_zeroshot_val.csv` chỉ có 100 câu nên được chấm trên đúng 100 câu đó; bảng **So sánh công bằng với LLM** chấm mọi model trên cùng 100 câu (`data/splits/llm_subset_val_ids.txt`).

## Các tab

1. **Một bình luận**: văn bản gốc → sau tiền xử lý (A) → một bảng với các cột Rule-based (A), TF-IDF (B), M1, M3, M6, BiLSTM (C) theo 10 khía cạnh, kèm độ tin cậy, độ trễ, và phần giải thích "Các phương pháp là gì?". Có thêm cột *từ bằng chứng* của **M6** (token có trọng số MIL cao nhất cho khía cạnh đó).
2. **Nhiều bình luận**: tải CSV có cột `text` hoặc dán nhiều dòng → báo cáo tỷ lệ khen/chê theo khía cạnh (output "mức hệ thống" của đề), tải kết quả CSV.
3. **Dữ liệu & đánh giá** (cần `data/processed/gold_val.csv`):
   - phân bố khía cạnh/cảm xúc và số sao của tập train/val (A);
   - chấm mọi file `predictions/pred_*_val.csv` bằng `evaluate.py` → bảng so sánh, Joint F1 theo khía cạnh;
   - xem các ô dự đoán sai theo loại lỗi `MISSED` / `SPURIOUS` / `WRONG_SENTIMENT`.

Không có dữ liệu gold thì tab 3 chỉ hướng dẫn chạy `python scripts/download_data.py && python -m src.preprocessing`.

Muốn sửa thư mục này mà không phải chủ: mở PR và cần chủ thư mục đồng ý.
