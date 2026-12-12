# Deep Learning & Fine-tune BamiBERT (ABSA)

**Chủ thư mục:** C

Triển khai 4 mô hình ABSA (dùng chung tokenizer BamiBERT, không cần tách từ ngoài):

- `bilstm`: 2-layer BiLSTM + Attention Pooling (mô hình Deep Learning cơ bản train từ đầu, không pretrain)
- `m1`: BamiBERT Shared Encoder + Linear Head (`[CLS]` → 10 × 4 lớp)
- `m3`: BamiBERT Aspect-Conditioned Cross-Attention (10 learnable queries, `d_model=256`, `4 heads`)
- `m6`: BamiBERT Aspect-Opinion Binding + Weighted MIL trên từng token evidence

Backbone mặc định là `Qualcomm-AI-Research/BamiBERT`; có thể đổi bằng
`--backbone` và ghim bằng `--backbone_revision` (mặc định đọc từ
`configs/paths.yaml`). Train và predict dùng cùng `src/preprocessing/` trước
khi gọi tokenizer. Môi trường phải dùng phiên bản `transformers` đã kiểm
chứng với BamiBERT theo `requirements.txt`.

## 1. Huấn luyện (có Early Stopping & Resume)

Chuẩn bị dữ liệu trước (nếu chưa có):

```bash
python scripts/download_data.py
python -m src.preprocessing
```

Train từng model (mặc định dùng `text_norm` từ `data/processed/preprocessed/`, early stopping theo `joint_micro_f1` trên tập `val` với `patience=5`):

```bash
python -m src.bamibert.train --model bilstm --epochs 30 --batch_size 32 --head_lr 1e-3 --dropout 0.3 --patience 5
python -m src.bamibert.train --model m1 --epochs 30 --batch_size 32 --patience 5
python -m src.bamibert.train --model m3 --epochs 30 --batch_size 32 --patience 5
python -m src.bamibert.train --model m6 --epochs 30 --batch_size 32 --patience 5
```

Resume nếu bị ngắt giữa chừng (tự tìm `last_checkpoint.pt` hoặc chỉ định đường dẫn):

```bash
python -m src.bamibert.train --model m3 --epochs 30 --patience 5 --resume auto
python -m src.bamibert.train --model m3 --epochs 30 --resume models/bamibert_m3/last_checkpoint.pt
```

Nếu muốn train trên văn bản gốc (`gold_*.csv`, cột `text`), thêm cờ `--raw_text`.

## 2. Chọn checkpoint và chấm TEST

Trong giai đoạn phát triển, `val` chỉ được dùng bên trong `train.py` để chọn epoch/checkpoint tốt nhất. Không dùng prediction cũ trên `val` cho demo hoặc báo cáo.

Checkpoint fine-tune có thể tải trực tiếp từ Hugging Face Hub. Nếu bỏ qua
`--repo_id` và `--revision`, lệnh đọc repo/tag mặc định trong `configs/paths.yaml`.
Sau khi tải về, ưu tiên dùng file local trong `models/`:

```bash
python -m src.bamibert.predict --checkpoint models/bamibert_m6/best_model.pt --split test
```

`predict.py` kiểm tra metadata `model_type`, `model_config` và
`model_state_dict`, rồi dùng tokenizer/config đi kèm checkpoint. Vì vậy artifact
tải từ Hub được xác nhận là checkpoint fine-tune của repo này, không phải
backbone BamiBERT gốc.

Sau khi đã chọn epoch từ `val`, train model cuối trên `train + val` trước khi chấm `test`:

```bash
python -m src.bamibert.final_train \
  --model m6 \
  --dev_checkpoint models/bamibert_m6/best_model.pt
```

Lệnh này sinh `models/bamibert_m6_final/final_model.pt` và `predictions/pred_bamibert_m6_test.csv`. Metric test chỉ dùng cho báo cáo cuối, không dùng để chỉnh epoch hay tham số.

Chấm duy nhất prediction test:

```bash
python evaluate.py --gold data/processed/gold_test.csv \
  --pred predictions/pred_bamibert_m6_test.csv --name bamibert_m6_test
```

## 3. Lưu ý

- Đẩy/tải model lên HF Hub, token, tag: xem [`docs/huggingface.md`](../../docs/huggingface.md).
- Muốn sửa thư mục này mà không phải chủ: mở PR và cần chủ thư mục đồng ý.
