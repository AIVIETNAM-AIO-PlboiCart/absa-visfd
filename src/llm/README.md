# LLM zero-shot / few-shot

**Chủ thư mục:** D

Prompt đặt ở `prompts/`. Giao diện Streamlit gọi Gemini zero-shot cùng lượt với các model khác khi user bấm **Phân tích** và hiển thị kết quả trong bảng; CLI/offline vẫn được hỗ trợ. API key ưu tiên `GEMINI_API_KEY`; `LLM_API_KEY` được hỗ trợ làm fallback.

- **Thiết kế và thử prompt:** chỉ dùng tập phát triển, không tạo số liệu báo cáo.
- **Chấm cuối:** chạy một lần trên `data/splits/llm_subset_ids.txt` (300 id từ test). Output: `pred_llm_<kiểu prompt>_test.csv`.
- **Không chỉnh prompt dựa trên kết quả test.**

Leader sinh 2 file id bằng `scripts/make_llm_subset.py` sau khi A có dữ liệu gold. Đây là luồng offline tùy chọn để đánh giá, không phải luồng giao diện.

## File

| File | Nội dung |
|---|---|
| `prompts/zeroshot.txt` | Prompt zero-shot: định nghĩa 10 khía cạnh + 4 nhãn, yêu cầu trả JSON. Không có ví dụ. |
| `backends.py` | Gọi Gemini / Claude / OpenAI bằng SDK chính thức. |
| `parse.py` | Đọc JSON trả về, chuẩn hóa nhãn; hỏng thì ghi `none` và cảnh báo. |
| `predict.py` | Chạy cả tập con, lưu câu trả lời thô vào `results/llm_raw/`, ghi file pred. |

## Chạy

```bash
pip install google-genai          # hoặc: anthropic / openai, tùy nhà cung cấp
# .env: GEMINI_API_KEY=...  (hoặc ANTHROPIC_API_KEY / OPENAI_API_KEY / LLM_API_KEY)

python -m src.llm "Màn hình đẹp nhưng pin tụt nhanh"            # thử 1 câu
python -m src.llm.predict --prompt zeroshot --split test --final --limit 5  # thử, không ghi file
python -m src.llm.predict --prompt zeroshot --split test --final --sleep 4
python evaluate.py --gold data/processed/gold_test.csv --pred predictions/pred_llm_zeroshot_test.csv \
                   --name llm_zeroshot_test --ids data/splits/llm_subset_ids.txt
```

- `--provider gemini|anthropic|openai`, `--model <tên>` để đổi model (mặc định: `gemini-3.6-flash`).
- Bị ngắt hoặc dính giới hạn API: chạy lại đúng lệnh, câu đã có trả lời không bị gọi lại.
- Sửa prompt thì cache tự đổi (tên file cache có hash của prompt).
- Prompt mới (vd. few-shot): thêm `prompts/<tên>.txt` rồi chạy `--prompt <tên>`.
- Test: `pytest tests/test_llm.py` (dùng LLM giả, không gọi API).

Chỉ chấm báo cáo bằng `gold_test.csv` và `pred_llm_zeroshot_test.csv`.

Muốn sửa thư mục này mà không phải chủ: mở PR và cần chủ thư mục đồng ý.
