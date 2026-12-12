## Mô tả

<!-- PR này làm gì? Thuộc nhiệm vụ nào trong bảng phân công? -->

## Kết quả trên tập test (nếu đây là artifact báo cáo)

<!-- Dán bảng tóm tắt mà evaluate.py in ra -->

## Checklist

- [ ] Code chạy được trên máy mình.
- [ ] Nếu có file prediction báo cáo: tên đúng dạng `pred_<method>[_<cấu hình>]_<split>.csv`, đã chạy `evaluate.py` trên `gold_test.csv` và qua bước kiểm tra format. Prediction `val` chỉ dùng nội bộ để chọn cấu hình/checkpoint.
- [ ] Không commit file dữ liệu, model, `.env`, API key hay file trong `results/`.
- [ ] Không dùng tập test để tuning.
- [ ] Notebook đã xóa output.
- [ ] Chỉ sửa trong thư mục của mình (nếu sửa thư mục người khác: đã được chủ thư mục đồng ý).
