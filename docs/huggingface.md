# Hugging Face Hub: BamiBERT ABSA

Nguyên tắc: **code lên GitHub, checkpoint lên Hugging Face Hub**. Không commit
checkpoint, tokenizer cache hoặc file model lớn vào Git.

## 1. Backbone và artifact của dự án

- Backbone/tokenizer chuẩn: [`Qualcomm-AI-Research/BamiBERT`](https://huggingface.co/Qualcomm-AI-Research/BamiBERT).
- BamiBERT nhận văn bản thô và tự token hóa; pipeline không dùng bộ tách từ
  tiếng Việt bên ngoài.
- Các model ABSA của dự án gồm `bilstm`, `m1`, `m3`, `m6`. `m1`, `m3`, `m6`
  fine-tune encoder BamiBERT; `bilstm` dùng cùng tokenizer nhưng embedding
  được train từ đầu.
- Repo checkpoint fine-tune của nhóm và revision được khai báo trong
  `configs/paths.yaml` bằng `hf_model_repo` và `hf_model_revision`.

BamiBERT được phát hành cho mục đích nghiên cứu/giáo dục theo BSD 3-Clause
Clear và Qualcomm Responsible AI License. Khi dùng cho báo cáo, ghi citation
theo model card.

## 2. Môi trường

Model card hướng dẫn `transformers<=5.5.0`; `requirements.txt` phải giữ một
phiên bản đã kiểm chứng trong khoảng tương thích đó. Không dùng bản mới hơn
chưa được smoke test với tokenizer BamiBERT.

## 3. Token và quyền truy cập

1. Đăng nhập https://huggingface.co, vào **Settings → Access Tokens → Create
   new token**.
2. C dùng token loại **Write** nếu cần upload; các thành viên chỉ tải model
   dùng token **Read**.
3. Lưu token vào `.env` ở thư mục gốc:

   ```text
   HF_TOKEN=hf_xxxxxxxxxxxxxxxx
   ```

Không gửi token qua chat và không commit `.env`.

Kiểm tra token:

```bash
python -c "from src.common.config import get_secret; from huggingface_hub import HfApi; print(HfApi(token=get_secret('HF_TOKEN')).whoami()['name'])"
```

## 4. Train và artifact local

Chuẩn bị dữ liệu và chạy một model:

```bash
python scripts/download_data.py
python -m src.preprocessing
python -m src.bamibert.train --model m6 --epochs 30 --patience 5
```

Mỗi run lưu trong `models/bamibert_<model>/`:

- `best_model.pt`: checkpoint dùng để suy luận;
- `last_checkpoint.pt`: checkpoint có optimizer/scheduler/RNG để resume;
- `tokenizer/`: tokenizer đúng với run;
- `encoder_config/`: config encoder để dựng model BamiBERT offline (BiLSTM không cần thư mục này);
- `history.json`: metric theo epoch.

Sau khi chọn epoch bằng `val`, `src.bamibert.final_train` lưu artifact cuối trong
`models/<run>_final/` với `final_model.pt`, tokenizer và (với BamiBERT) encoder config.
Runtime ưu tiên artifact này, sau đó mới đến `best_model.pt` của run phát triển.

`best_model.pt` và `last_checkpoint.pt` là checkpoint PyTorch của code trong
Git, không phải một class `PyTorchModelHubMixin`. Vì vậy khi upload, phải
upload cả checkpoint, tokenizer, encoder config và commit code tương ứng.

## 5. Upload checkpoint lên Hub

Sau khi chọn model tốt nhất, upload nguyên thư mục artifact:

```python
from huggingface_hub import HfApi
from src.common.config import get_secret, get_setting

api = HfApi(token=get_secret("HF_TOKEN"))
repo = get_setting("hf_model_repo")
api.create_repo(repo_id=repo, repo_type="model", private=True, exist_ok=True)
api.upload_folder(
    repo_id=repo,
    repo_type="model",
    folder_path="models/bamibert_m6",
    path_in_repo="m6",
    commit_message="Upload BamiBERT ABSA m6 checkpoint",
)
```

Tạo tag/revision sau khi upload và cập nhật `hf_model_revision` trong
`configs/paths.yaml`. Revision phải gắn với commit code đã train và file
`history.json` tương ứng.

## 6. Tải artifact và suy luận

Chạy trực tiếp từ repo đã cấu hình (mặc định là model `m6` và tag `v1.0`):

```bash
python -m src.bamibert.predict \
  --repo_id absa-visfd-team/bamibert-absa-visfd \
  --revision v1.0 \
  --model m6 \
  --split test
```

`predict.py` tự tải đúng thư mục checkpoint và tokenizer đi kèm. Lệnh trên chỉ là
suy luận/diagnostic từ artifact Hub; kết quả final của nhóm phải sinh bằng pipeline
final retrain trước. Script kiểm tra
metadata `model_type`, `model_config`, `model_state_dict` trước khi chạy để phân
biệt checkpoint fine-tune của dự án với backbone BamiBERT gốc. Có thể dùng
`--checkpoint <path>/best_model.pt` cho artifact local. Cả hai cách phải dùng cùng
`src/preprocessing/` như lúc train. Không dùng `main` hoặc model revision mới
nhất nếu không có chủ ý đổi phiên bản.
