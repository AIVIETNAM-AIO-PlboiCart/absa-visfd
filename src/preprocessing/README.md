# Tiền xử lý

**Chủ thư mục:** A (phối hợp với C về quy tắc chuẩn hóa đầu vào BamiBERT)

Chuẩn hóa teencode/viết tắt, chữ kéo dài và Unicode. Dùng chung cho rule-based, TF-IDF, BamiBERT, API và demo: **lúc suy luận phải gọi đúng module này** để văn bản giống hệt lúc train. BamiBERT nhận văn bản thô nên pipeline không dùng bước tách từ ngoài. Module KHÔNG ghi đè file gold.

Muốn sửa thư mục này mà không phải chủ: mở PR và cần chủ thư mục đồng ý.

## Dùng thế nào? Có 2 cách

| Bạn cần | Cách dùng |
|---|---|
| File CSV đã tiền xử lý để train/đánh giá | **Cách 1:** chạy lệnh, đọc file CSV |
| Xử lý văn bản trong code (API, demo, thử nghiệm cấu hình) | **Cách 2:** `import` hàm |

Cả hai cách cho **cùng một kết quả** (cách 1 gọi lại các hàm của cách 2).

### Cách 1: chạy lệnh, sinh file CSV

Chạy **từ thư mục gốc repo**, sau khi đã có `data/processed/gold_*.csv` (`python scripts/download_data.py`):

```bash
python -m src.preprocessing
```

Kết quả:

```
data/processed/preprocessed/
├── preprocessed_train.csv
├── preprocessed_val.csv
└── preprocessed_test.csv
```

Mỗi file = **mọi cột của file gold** (`id, text, n_star, has_others`, 10 khía cạnh) + cột **`text_norm`** (văn bản đã chuẩn hóa). Cột `text` vẫn là văn bản gốc.

Các file này **không commit** (`data/processed/` nằm trong `.gitignore`): mỗi người tự chạy lệnh trên. Sửa luật tiền xử lý xong thì chạy lại.

Đọc file bằng `read_preprocessed` (**không dùng `pd.read_csv` trơn**; dùng cột `text_norm` làm đầu vào cho BamiBERT tokenizer/model):

```python
from src.common.config import get_path
from src.preprocessing import read_preprocessed

train = read_preprocessed(get_path("processed_dir") / "preprocessed" / "preprocessed_train.csv")
X_train = train["text_norm"]
```

`read_preprocessed` làm giống `read_gold` (kiểm tra cột, id trùng, nhãn hợp lệ, giữ `none` là chuỗi). Không dùng được `read_gold` cho file này vì nó có thêm cột `text_norm` nên `read_gold` báo lỗi sai cột.

### Cách 2: import hàm trong code

```python
from src.preprocessing import preprocess_text, preprocess_dataframe

# Một bình luận (API, demo, rule-based)
preprocess_text("Máy ko bt dùng, pin trâu lắm, giá 8tr990")
# -> 'máy không biết dùng, pin trâu lắm, giá 8 triệu 990'

# Cả DataFrame: trả về bản sao có thêm cột text_norm, không sửa df gốc
from src.common.config import get_path
from src.common.io import read_gold
gold_val = read_gold(get_path("processed_dir") / "gold_val.csv")
val = preprocess_dataframe(gold_val)
```

Notebook: nhớ chạy ô import đầu tiên trong `notebooks/README.md` để `import src...` hoạt động.

## Các hàm

| Hàm | Đầu vào → đầu ra | Ai dùng |
|---|---|---|
| `preprocess_text(text, segment=False)` | 1 chuỗi → 1 chuỗi. **Điểm vào chính.** Với BamiBERT giữ `segment=False`; không tách từ ngoài | Mọi người, đặc biệt API/demo |
| `preprocess_dataframe(df, text_col="text")` | DataFrame → bản sao + cột `text_norm` | B, C, A |
| `normalize_text(text, teencode_map=None, collapse_repeats=True)` | 1 chuỗi → 1 chuỗi; có tùy chọn để thử cấu hình | B khi so sánh có/không tiền xử lý |
| `read_preprocessed(path)` | Đọc `preprocessed_*.csv` có kiểm tra format (như `read_gold`, nhưng có cột `text_norm`) | B, C, D |
| `write_preprocessed_splits(gold_dir, out_dir)` | Sinh các file `preprocessed_*.csv` (cách 1 gọi hàm này) | Hiếm khi gọi trực tiếp |
| `segment_text(text)` | API tương thích cũ; không thuộc pipeline BamiBERT và hiện báo `NotImplementedError` | Không dùng |

Tùy chọn của `normalize_text` (cũng có ở `preprocess_text`, `preprocess_dataframe`):
- `collapse_repeats=False`: không rút gọn chữ kéo dài / dấu câu lặp.
- `teencode_map={...}`: dùng từ điển riêng **thay cho** từ điển mặc định; khi đó các luật theo ngữ cảnh (`bt`, `kh`, `v`, ...) cũng **không** chạy. `teencode_map={}` = không thay teencode.

## Module làm gì với văn bản

Theo thứ tự:

1. Unicode về NFC, bỏ ký tự vô hình (zero-width), chuyển chữ thường.
   Đồng nhất vị trí dấu thanh ở âm tiết mở `oa`, `oe`, `uy` về kiểu "hòa" (kiểu phổ biến hơn trong train):
   `hoà` → `hòa`, `khoẻ` → `khỏe`, `thuỳ` → `thùy`. Không đụng `quý`, `hoạt`, `toàn`.
2. Rút gọn chữ kéo dài và dấu câu lặp: `đẹppppp` → `đẹp`, `!!!` → `!`, `...` → `.`. Tiếng cười `kkkkkk` → `kkk` (không thành `k` = "không"). Token có chữ số giữ nguyên.
3. Luật theo ngữ cảnh chạy trước từ điển: `sd` → "sử dụng" (trừ "thẻ sd"), `8tr990` → "8 triệu 990".
4. Thay teencode theo từ điển `DEFAULT_TEENCODE_MAP` (chỉ thay nguyên từ: `5k`, `a51` không bị đụng).
5. Luật theo ngữ cảnh chạy sau từ điển, cho các từ nhiều nghĩa:

| Từ | Thành | Giữ nguyên / ngoại lệ |
|---|---|---|
| `bt` | "biết" sau phủ định/"chưa"/"mới" hoặc trước "là"; còn lại "bình thường" | |
| `kh` | "khách hàng" sau "phục vụ", "hài lòng", "của"...; còn lại "không" | |
| `ch` | "chưa" khi trước "được/biết/hết/dùng" | `ch play`, các ca khác |
| `thui` | "thôi" | "tối thui", "đen thui" |
| `m`, `t` | "mình", "tôi" | `4 m` (megapixel), `6.t` |
| `h` | "giờ"; `h qua` → "hôm qua" | `h+` (sóng), "chữ h" |
| `v.v`, `v..v`, `v.v.v` | "vân vân" | `v.v` = "vui vẻ" (rất hiếm) **chưa xử lý**, cũng thành "vân vân" |
| `v` | "vậy" | `:v` (emoticon), `c.v` (chữ cái + dấu chấm) |

6. Gộp khoảng trắng thừa.

### Lỗi chính tả

Chỉ sửa một **danh sách chọn tay**, theo 3 điều kiện (phải đủ cả ba mới được thêm):

1. xuất hiện **≥ 8 lần** trong train;
2. **không phải từ đúng** trong tiếng Việt (hoặc luôn rõ nghĩa trong bình luận điện thoại);
3. đã xem ngữ cảnh thật trong train và chỉ có một nghĩa.

Đã sửa: `bin` → `pin` (114 ca), `sài` → `xài` (820 ca, trừ "sài gòn"), `xạc` → `sạc`, `rùi` → `rồi`, `nhưg` → `nhưng`, `wá` → `quá`, `androi` → `android`, `blutooth` → `bluetooth`, `9trieu` → `9 triệu`.

**Không làm:**
- Khôi phục dấu: chỉ 3/7.786 bình luận không có dấu.
- Bỏ dấu, thêm dấu cho văn bản thiếu dấu, bỏ emoji, bỏ dấu câu, bỏ từ dừng.
- Sửa lỗi gõ ngẫu nhiên chỉ xuất hiện dưới 8 lần (đuôi dài, khoảng 0,8% số token): để model tự chịu.
