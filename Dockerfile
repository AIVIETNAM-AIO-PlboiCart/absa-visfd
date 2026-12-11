# Image chạy được mọi phần của dự án: demo Streamlit, API FastAPI, train/predict, evaluate.py.
# Dữ liệu, model, .env KHÔNG nằm trong image: docker-compose.yml gắn thư mục repo vào /app khi chạy.
#
#   docker compose up demo        -> http://localhost:8501
#   docker compose up api         -> http://localhost:8000/docs
#   docker compose run --rm app python evaluate.py ...   (chạy lệnh bất kỳ)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/root/.cache/huggingface

WORKDIR /app

# torch bản CPU (nhẹ hơn nhiều so với bản có CUDA; chạy được cả Mac chip M và máy Intel/AMD)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# Cài thư viện trước khi chép code: sửa code không phải cài lại thư viện
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8501 8000
CMD ["streamlit", "run", "demo/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
