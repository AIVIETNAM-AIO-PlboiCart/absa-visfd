# Chạy dự án bằng Docker

Không cần cài Python hay thư viện. Chỉ cần [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Mac, Windows) hoặc Docker Engine (Linux).

## Lần đầu

```bash
git clone https://github.com/AIVIETNAM-AIO-PlboiCart/absa-visfd.git
cd absa-visfd
cp .env.example .env          # Windows: copy .env.example .env -> điền HF_TOKEN nếu Hub private, GEMINI_API_KEY nếu dùng LLM
docker compose build          # lần đầu khoảng 5-10 phút (tải torch, transformers...)
```

Tải dữ liệu và tiền xử lý (một lần, sinh `data/processed/`):

```bash
docker compose run --rm app python scripts/download_data.py
docker compose run --rm app python -m src.preprocessing
```

## Chạy demo / API

```bash
docker compose up demo        # mở http://localhost:8501
docker compose up api         # mở http://localhost:8000/docs
docker compose up demo api    # chạy cả hai
```

Tắt: `Ctrl+C` (hoặc `docker compose down`).

## Chạy lệnh bất kỳ

Các lệnh offline trong README chạy được bằng cách thêm `docker compose run --rm app` phía trước. Demo và API vẫn chạy bằng `docker compose up` ở mục trên:

```bash
docker compose run --rm app python -m src.rule_based.predict --split test
docker compose run --rm app python -m src.tfidf.train --config combo_prep --split test --name tfidf
docker compose run --rm app python -m src.bamibert.final_train --model m6 \
    --dev_checkpoint models/bamibert_m6/best_model.pt
docker compose run --rm app python -m src.llm.predict --prompt zeroshot --sleep 4
docker compose run --rm app python evaluate.py --gold data/processed/gold_test.csv \
    --pred predictions/pred_rule_test.csv --name rule_test
docker compose run --rm app pytest
docker compose run --rm app bash          # mở terminal bên trong container
```

File sinh ra (`predictions/`, `results/`, `models/`) nằm ngay trong thư mục repo trên máy bạn.

## Khi nào cần build lại

- Sửa code: **không** cần, tải lại trang demo (hoặc chạy lại lệnh) là được.
- Sửa `requirements.txt` hoặc `Dockerfile`: chạy `docker compose build`.

## Lưu ý

- Image dùng torch bản CPU. Train BamiBERT nên chạy trên Colab/GPU như trước; Docker dùng để chạy demo, API, predict, evaluate.
- Model của C: runtime ưu tiên `models/<run>_final/final_model.pt`, sau đó `models/bamibert_<m>/best_model.pt` hoặc `models/bilstm/best_model.pt`; nếu thiếu mới tải từng model từ Hugging Face. Bản tải về được giữ trong volume `hf-cache`.
- Dữ liệu, model, `.env` không được đóng vào image (xem `.dockerignore`).
- Cổng 8501 / 8000 đang bận: sửa phần `ports` trong `docker-compose.yml`, ví dụ `"8502:8501"`.
- Linux: file do container sinh ra thuộc quyền `root`. Nếu cần, chạy `sudo chown -R $USER .` trong thư mục repo.
