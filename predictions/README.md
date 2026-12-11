# File dự đoán

**Chủ:** mỗi người ghi file của phương pháp mình.

## Tên file

```
pred_<method>[_<cấu hình>]_<split>.csv
```

| Ví dụ | Ý nghĩa |
|---|---|
| `pred_bamibert_m6_test.csv` | BamiBERT, cấu hình `m6`, trên test (chỉ sinh **một lần**, vào cuối dự án) |
| `pred_llm_zeroshot_test.csv` | LLM zero-shot, trên tập con test (`llm_subset_ids.txt`) |

Các file dùng cho số liệu báo cáo phải có hậu tố `_test.csv` và được chấm với `gold_test.csv`. Prediction của tập phát triển (nếu cần cho chọn cấu hình/checkpoint nội bộ) không phải số liệu báo cáo.

## Format

Xem `docs/format_spec.md` mục 4. Ghi bằng `src.common.io.write_pred` để được kiểm tra format trước khi lưu.

## Commit

File `pred_*.csv` **được commit** (nhẹ, là sản phẩm bàn giao). Kết quả chấm trong `results/` thì **không** commit.
