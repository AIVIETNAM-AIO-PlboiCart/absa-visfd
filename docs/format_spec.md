# Quy ước format và nhãn

> Tài liệu chính thức. Danh sách nhãn trong code: `src/common/labels.py` (nguồn duy nhất).
> Đọc/ghi file: dùng `src/common/io.py` (`read_gold`, `read_pred`, `write_pred`).

## 1. Nhãn

| Khía cạnh (cột) | Tiếng Việt |
|---|---|
| SCREEN | Màn hình |
| CAMERA | Camera |
| FEATURES | Tính năng |
| BATTERY | Pin |
| PERFORMANCE | Hiệu năng |
| STORAGE | Bộ nhớ |
| DESIGN | Thiết kế |
| PRICE | Giá |
| GENERAL | Đánh giá chung |
| SER&ACC | Dịch vụ & phụ kiện |

Giá trị mỗi ô: `positive`, `negative`, `neutral`, hoặc `none` (khía cạnh không được nhắc đến).

## 2. Chuyển nhãn gốc `{ASPECT#Polarity};...`

- `Positive` / `Negative` / `Neutral` → chữ thường.
- Khía cạnh không xuất hiện → `none`.
- **Bỏ tag `{OTHERS}`** (đã chốt). Bình luận chỉ có OTHERS → 10 ô `none`, cột phụ `has_others = 1`. Cột này không dùng để chấm.
- Một khía cạnh có 2 cảm xúc khác nhau trong cùng bình luận: pipeline phát hiện và dừng, không tự chọn hoặc làm mất một nhãn; cần xử lý dữ liệu trước khi sinh gold.
- Tag lạ (khía cạnh ngoài danh sách) → script **báo lỗi**, không bỏ qua.

## 3. File gold: `data/processed/gold_{train,val,test}.csv`

```
id,text,n_star,has_others,SCREEN,CAMERA,FEATURES,BATTERY,PERFORMANCE,STORAGE,DESIGN,PRICE,GENERAL,SER&ACC
```

`text` là văn bản **gốc**, chưa tiền xử lý.

## 4. File dự đoán: `predictions/pred_<method>[_<cấu hình>]_<split>.csv`

```
id,SCREEN,CAMERA,FEATURES,BATTERY,PERFORMANCE,STORAGE,DESIGN,PRICE,GENERAL,SER&ACC
```

`<split>` là `val` hoặc `test`, ví dụ `pred_tfidf_val.csv`, `pred_bamibert_m6_test.csv`. Xem thêm `predictions/README.md`.

Ví dụ với bình luận "Máy chạy mượt, pin trâu nhưng camera chụp đêm tệ, giá hơi chát":

```
id,SCREEN,CAMERA,FEATURES,BATTERY,PERFORMANCE,STORAGE,DESIGN,PRICE,GENERAL,SER&ACC
test_00001,none,negative,none,positive,positive,none,none,negative,none,none
```

## 5. Quy tắc chung

- UTF-8, dấu phẩy, header đúng thứ tự như trên.
- Gold và pred được ghép **theo `id`**, không theo thứ tự dòng.
- `id` = `<split>_<số thứ tự dòng trong file gốc, ĐẾM TỪ 1, 5 chữ số>`, ví dụ `train_00001`, `val_00001`, `test_00001`. Split `dev` của dataset gốc được đổi tên thành `val`. Id sinh một lần trong `scripts/download_data.py`, không bao giờ đổi.
- **Ô trống hoặc NaN là lỗi format.** Không có khía cạnh thì ghi `none`.

## 6. Quyết định chờ chốt

| # | Vấn đề | Ai cung cấp số liệu / đề xuất | Ai chốt | Trạng thái |
|---|---|---|---|---|
| 1 | Một khía cạnh có 2 cảm xúc khác nhau trong cùng bình luận | `download_data.py` báo ID và dừng trước khi ghi gold | Leader | Pipeline đang fail-closed |
| 2 | Backbone và tokenizer cho model ngôn ngữ | C đề xuất BamiBERT | C + Leader | ✅ Dùng `Qualcomm-AI-Research/BamiBERT`; không cần tách từ ngoài |
| 3 | Quy tắc chuẩn hóa teencode và dấu | A | A, báo C | ✅ Đã chốt, xem mục 7 |

Khi chốt xong: sửa bảng này, ghi quy tắc vào mục tương ứng, rồi cập nhật `requirements.txt` nếu có thêm thư viện.

## 7. Tiền xử lý văn bản (quyết định #3, đã chốt)

Code: `src/preprocessing/` (chủ thư mục: A). Chi tiết từng luật: [`src/preprocessing/README.md`](../src/preprocessing/README.md).

- **Một điểm vào duy nhất:** `preprocess_text(text)`. Lúc train và lúc suy luận (API, demo) phải gọi cùng hàm này.
- **Không sửa file gold.** `python -m src.preprocessing` đọc `gold_{train,val,test}.csv` và ghi
  `data/processed/preprocessed/preprocessed_{train,val,test}.csv` (không commit) = mọi cột của gold + cột `text_norm`.
  Đọc bằng `src.preprocessing.read_preprocessed` (kiểm tra format như `read_gold`).
- **Các bước chuẩn hóa:**
  1. Unicode NFC, bỏ ký tự vô hình, chữ thường.
  2. Dấu thanh ở âm tiết mở `oa`, `oe`, `uy` thống nhất về kiểu "hòa": `hoà` → `hòa`, `khoẻ` → `khỏe`.
  3. Rút gọn chữ kéo dài và dấu câu lặp (`đẹppp` → `đẹp`, `!!!` → `!`). Token có chữ số giữ nguyên.
  4. Teencode và viết tắt theo từ điển `DEFAULT_TEENCODE_MAP`, kèm luật theo ngữ cảnh cho từ nhiều nghĩa (`bt`, `kh`, `ch`, `m`, `t`, `h`, `v`...).
     Từ điển chỉ xây từ tập **train**; lỗi chính tả chỉ sửa khi xuất hiện ≥ 8 lần trong train và chỉ có một nghĩa.
- **Không làm:** khôi phục dấu (chỉ 3/7.786 bình luận train không có dấu), bỏ emoji, bỏ dấu câu, bỏ từ dừng.
- **Tách từ:** không thuộc pipeline BamiBERT. BamiBERT nhận văn bản thô và tự token hóa; train và inference phải dùng cùng quy tắc `preprocess_text`/`text_norm`, sau đó cùng tokenizer BamiBERT. Hàm `segment_text` chỉ còn là API tương thích cũ, không được gọi bởi pipeline model.
