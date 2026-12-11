# Dùng model TF-IDF cho API/demo

Model: TF-IDF + Logistic Regression, cấu hình `combo_prep` (Joint F1 trên val là 0.762, dự đoán khoảng 1 ms/câu trên CPU, không cần GPU).

**Tóm tắt:** không cần viết hàm mới. `src/tfidf/model.py` đã có sẵn 2 thứ:

| Hàm | Làm gì |
|---|---|
| `TfidfABSA.load(path)` | Nạp model từ file `.joblib` |
| `model.predict(text)` | Nhận **một câu** hoặc **list câu** → trả về DataFrame 10 cột khía cạnh, giá trị `positive/negative/neutral/none` |

Tiền xử lý (teencode, dấu…) **đã nằm trong model**: truyền câu gốc người dùng gõ vào là được.

---

## 1. Lấy file model

File model **không có trên Git** (`models/` bị ignore). Tự sinh trong repo, mất khoảng 10 giây:

```bash
cd absa-visfd
source .venv/bin/activate              # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/download_data.py        # nếu chưa có data/processed/gold_*.csv
python -m src.tfidf.train --config combo_prep --split test --name tfidf
# → models/tfidf/model_tfidf.joblib  (khoảng 20 MB; cấu hình combo_prep)
```

Nên **tự sinh** thay vì xin file từ máy người khác. File `.joblib` phụ thuộc phiên bản scikit-learn: tự sinh trong môi trường của mình thì chắc chắn khớp. Train lại cho cùng kết quả, vì Logistic Regression không có yếu tố ngẫu nhiên.

## 2. Dự đoán

```python
from src.tfidf.model import TfidfABSA

model = TfidfABSA.load("models/tfidf/model_tfidf.joblib")
print(model.config_name)                # combo_prep: cấu hình đã dùng để train

pred = model.predict("Pin k trâu lắm, camera đẹp, giá hơi cao")
row = pred.iloc[0]                     # một câu → DataFrame 1 dòng
print(row.to_dict())
# {'SCREEN': 'none', 'CAMERA': 'positive', 'FEATURES': 'none', 'BATTERY': 'negative',
#  'PERFORMANCE': 'none', 'STORAGE': 'none', 'DESIGN': 'positive', 'PRICE': 'negative',
#  'GENERAL': 'none', 'SER&ACC': 'none'}
```

Nhiều câu một lúc (nhanh hơn gọi từng câu):

```python
pred = model.predict(["Máy lag quá, nhân viên nhiệt tình", "Pin trâu"])   # 2 dòng, theo đúng thứ tự
```

Chỉ lấy các khía cạnh được nhắc, kèm tên tiếng Việt (dùng nhãn chung của repo, không gõ lại):

```python
from src.common.labels import ASPECT_VI, SENTIMENT_VI

found = {ASPECT_VI[a]: SENTIMENT_VI[s] for a, s in row.items() if s != "none"}
# {'Camera': 'tích cực', 'Pin': 'tiêu cực', 'Thiết kế': 'tích cực', 'Giá': 'tiêu cực'}
```

## 3. Dùng trong API (FastAPI) / Streamlit

**Load một lần** lúc khởi động, mỗi request chỉ gọi `predict`:

```python
# FastAPI
from fastapi import FastAPI
from src.tfidf.model import TfidfABSA

app = FastAPI()
MODEL = TfidfABSA.load("models/tfidf/model_tfidf.joblib")     # load 1 lần (khoảng 0.05 giây)

@app.post("/predict/tfidf")
def predict(text: str) -> dict[str, str]:
    return MODEL.predict(text).iloc[0].to_dict()
```

```python
# Streamlit
import streamlit as st
from src.tfidf.model import TfidfABSA

@st.cache_resource                                        # không load lại mỗi lần bấm nút
def get_model():
    return TfidfABSA.load("models/tfidf/model_tfidf.joblib")

text = st.text_area("Nhập bình luận")
if text:
    st.table(get_model().predict(text).T.rename(columns={0: "cảm xúc"}))
```

Đường dẫn: nếu muốn đúng quy ước repo (không viết cứng), dùng
`get_path("models_dir") / "tfidf" / "model_tfidf.joblib"` (`from src.common.config import get_path`).

## 4. Điều kiện để chạy được

| Điều kiện | Nếu không đúng |
|---|---|
| Code chạy **trong repo** (hoặc gốc repo nằm trong `sys.path`) | `ModuleNotFoundError: No module named 'src'`. File `.joblib` cần import lại `src.tfidf.model` và `src.tfidf.text` (bao gồm module tiền xử lý `src/preprocessing/`) |
| Cùng phiên bản scikit-learn với lúc train | Cảnh báo `InconsistentVersionWarning`, có thể đoán sai. Tự train lại theo mục 1 là hết |
| Không đổi tên hay chuyển `src/tfidf/model.py`, `src/tfidf/text.py` | Không load được file cũ, phải train lại |

## 5. Không làm

| Đừng | Vì sao |
|---|---|
| Gọi `model.fit(...)` | `fit` là **train lại từ đầu** (cần nhãn), sẽ ghi đè model. Lỗi ngay, hoặc tệ hơn là chạy được nhưng thành model kém |
| Gọi `model.classifiers["BATTERY"].predict(...)` | Bộ phân loại bên trong chỉ nhận ma trận số, không nhận chữ. `TfidfABSA.predict` đã gói đủ các bước |
| Tự tiền xử lý câu trước khi `predict` | Không cần: `predict` đã gọi bước tiền xử lý. Làm thêm cũng không sai, chỉ thừa |
| Load file `.joblib` không rõ nguồn gốc | `joblib`/pickle có thể chạy code khi load. Chỉ load file tự sinh hoặc của nhóm |

## 6. Giới hạn nên nói khi demo

- **Không có độ tin cậy (%)**: model chỉ trả nhãn. Có thể thêm sau nếu demo cần (Logistic Regression hỗ trợ `predict_proba`).
- Dựa trên **từ/cụm từ**: dễ sai với câu mỉa mai, phủ định xa ("không phải là tệ"), khía cạnh ngầm ("cầm hơi nóng"). BamiBERT xử lý các trường hợp này tốt hơn.
- Khía cạnh **STORAGE** (bộ nhớ) rất ít dữ liệu, kết quả kém tin cậy.
- So sánh nhanh để nói trong demo: TF-IDF khoảng 1 ms/câu trên CPU, model 20 MB. BamiBERT chính xác hơn nhưng chậm và nặng hơn nhiều.

Chi tiết model và các cấu hình đã thử: `src/tfidf/README.md`, `src/tfidf/EXPERIMENTS.md`.
