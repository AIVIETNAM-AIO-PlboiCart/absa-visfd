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

Luồng giao diện hiện tại chỉ gồm một thao tác chính: user nhập **một bình luận** vào ô `Bình luận`, demo chạy các phương pháp đang sẵn sàng rồi trả về bảng nhãn theo 10 khía cạnh. Demo không mở các luồng batch hoặc đánh giá dữ liệu thành các tab riêng.

| Model | Đọc từ |
|---|---|
| M1, M3, M6, BiLSTM (C) | `models/bamibert_m1/`, `models/bamibert_m3/`, `models/bamibert_m6/`, `models/bilstm/`, mỗi thư mục có `best_model.pt`, `tokenizer/`, `encoder_config/` do C train. Chưa có checkpoint local nào thì demo tải từ HF Hub theo `hf_model_repo`, `hf_model_revision` trong `configs/paths.yaml` (`HF_TOKEN` trong `.env` nếu repo private) |
| TF-IDF (B) | `models/tfidf/model_tfidf.joblib` |
| LLM zero-shot (D) | Gọi Gemini trực tiếp cho chính bình luận user nhập (cần `pip install google-genai` và `LLM_API_KEY` trong `.env`) |

Thiếu model nào thì cột đó không hiện, các cột khác vẫn chạy. Thêm/train lại model xong thì tải lại trang (hoặc khởi động lại `streamlit`).

Model TF-IDF (B) đọc từ `models/tfidf/model_tfidf.joblib`. File này không có trên Git; tự sinh (khoảng 10 giây, cần dữ liệu gold):

```bash
python -m src.tfidf.train --config combo_prep --split test --name tfidf
```

Chưa có file thì demo vẫn chạy, chỉ thiếu cột TF-IDF.

## LLM zero-shot (D)

Khi user nhập một bình luận mới, cột LLM sẽ được thêm vào bảng nếu SDK Gemini và API key đã sẵn sàng; mỗi bình luận mới có thể mất vài giây và một lượt gọi API. Demo luôn gọi LLM cho chính nội dung user nhập, không tra cứu prediction đã lưu.

Các lệnh chạy LLM trên tập con và chấm bằng `evaluate.py` được thực hiện ngoài giao diện, theo hướng dẫn trong [`src/llm/README.md`](../src/llm/README.md).

Muốn sửa thư mục này mà không phải chủ: mở PR và cần chủ thư mục đồng ý.
