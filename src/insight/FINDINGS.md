# Phát hiện chính (insight)

Dữ liệu: nhãn gold **train + val**, 8898 review (1★ 1443, 2★ 648, 3★ 1168, 4★ 1454, 5★ 4185). Không dùng test.
Tái tạo: `notebooks/insight.ipynb` (logic trong `src/insight/analysis.py`), hình trong `results/insight/`.

## Câu hỏi 1: khía cạnh nào kéo số sao xuống?

Hồi quy tuyến tính `n_star ~` 30 biến 0/1 (`<khía cạnh>_<cảm xúc>`; mốc so sánh là "không nhắc"), R² = 0.618. Hệ số = số sao thay đổi trung bình khi khía cạnh bị chê, giữ nguyên các khía cạnh khác. KTC 95% bằng bootstrap (1000 lần). `impact = hệ số × % review chê khía cạnh đó`.

| Khía cạnh | Hệ số khi bị chê | KTC 95% | % review chê | impact | Sao TB khi chê / không nhắc |
|---|---|---|---|---|---|
| GENERAL | −1.08 | [−1.16, −1.01] | 12.1% | −0.131 | 1.57 / 3.35 |
| SER&ACC | −0.70 | [−0.80, −0.60] | 6.3% | −0.045 | 2.04 / 3.61 |
| PERFORMANCE | −0.58 | [−0.64, −0.51] | 19.2% | **−0.110** | 2.38 / 3.60 |
| FEATURES | −0.50 | [−0.56, −0.44] | 21.3% | **−0.107** | 2.67 / 3.88 |
| PRICE | −0.43 | [−0.56, −0.30] | 4.0% | −0.017 | 2.33 / 3.56 |
| SCREEN | −0.36 | [−0.45, −0.25] | 4.8% | −0.017 | 2.72 / 3.69 |
| CAMERA | −0.34 | [−0.43, −0.27] | 8.0% | −0.027 | 2.80 / 3.58 |
| BATTERY | −0.31 | [−0.37, −0.24] | 15.5% | −0.047 | 2.86 / 3.48 |
| STORAGE | −0.21 | [−0.67, +0.26] | 0.3% | −0.001 | 2.83 / 3.70 |
| DESIGN | −0.15 | [−0.26, −0.04] | 3.8% | −0.006 | 3.32 / 3.58 |

1. **Chê dịch vụ & phụ kiện (SER&ACC) "nặng" nhất trong các khía cạnh cụ thể** (−0.70 sao). Người mua chê nhân viên, giao hàng hay bảo hành thì cho sao thấp hơn so với khi chê pin hay camera. Bỏ qua GENERAL vì đó là "đánh giá chung", gần như trùng với chính số sao (chê chung → 1.57★ trung bình).
2. **Hiệu năng (PERFORMANCE) và tính năng (FEATURES) kéo sao xuống nhiều nhất trên toàn tập** (impact −0.110 và −0.107). Hai khía cạnh này vừa bị chê thường xuyên (19–21% review), vừa làm mất khoảng 0.5 sao mỗi lần. SER&ACC nặng hơn nhưng ít bị chê (6.3%), nên tác động tổng chỉ bằng khoảng 40%.
3. **Pin bị chê nhiều nhưng "nhẹ tay".** 15.5% review chê pin, nhưng mỗi lần chỉ mất 0.31 sao. Người dùng chấp nhận pin yếu hơn là chấp nhận máy lag hay dịch vụ kém. **Thiết kế** gần như không ảnh hưởng (−0.15). **STORAGE** quá ít mẫu (0.3%), KTC chứa 0 nên không kết luận được.

## Câu hỏi 2: review điểm cao nhưng vẫn có phàn nàn

4. **Gần 1/3 review 4–5★ vẫn có phàn nàn: 1827 / 5639 (32.4%).** Đa số chỉ chê một khía cạnh (1453 review, 80%), trung bình 1.24 khía cạnh mỗi review. Số sao che mất thông tin này. Đây chính là lý do cần ABSA.
5. **Trong review điểm cao, người dùng chê nhiều nhất tính năng (32.3%), pin (27.4%), hiệu năng (21.1%), camera (13.3%).** Đây là những điểm trừ "chấp nhận được": khen tổng thể nhưng ghi chú một nhược điểm. Ví dụ:
   - 5★, FEATURES: "Pin tốt có sạc nhanh 18w came cũng ổn 6gb giá 4tr quá ổn cho hàng việt nam, loa hơi bé 1 chút thôi"
   - 5★, BATTERY: "Đã sử dụng khoảng hơn 1 năm và mọi thứ không vấn đề gì, camera rất ưng ý nhưng chỉ có điều pin thấp."
   - 4★, PERFORMANCE: "Máy cũng khá tốt. Vừa mua hôm qua.đa nhiệm hơi lag. NV nhiệt tình."

   Ngược lại, chê **dịch vụ** (5.4%) và **chê chung** (2.0%) hiếm khi đi kèm điểm cao. Điều này khớp với câu hỏi 1: hai khía cạnh đó kéo sao mạnh nhất.
6. **Chiều ngược lại: 11 review 1–2★ mà chỉ có nhãn khen.** Ví dụ: 1★ "sản phẩm bị lỗi hở viền màn hình…" nhưng không có nhãn chê nào. Đây nhiều khả năng là **nhiễu nhãn** (gán thiếu nhãn) hoặc người dùng chọn nhầm số sao. Số lượng rất nhỏ (0.1%), không ảnh hưởng đến các kết luận trên.

## Mức hệ thống: chạy trên dự đoán thay vì nhãn gold

7. **Dự đoán của TF-IDF (`combo_a`) tái hiện được insight.** Trên val (703 review ≥ 4★):

| | Gold | Dự đoán TF-IDF |
|---|---|---|
| Review ≥ 4★ có phàn nàn | 223 (31.7%) | 200 (28.4%) |
| Top 3 khía cạnh bị chê | FEATURES, PERFORMANCE, BATTERY | FEATURES, BATTERY, PERFORMANCE |
| Cờ "điểm cao có phàn nàn" | — | precision 0.78, recall 0.70 |

Model đếm thiếu khoảng 10% số review có phàn nàn (recall 0.70), vì lời chê trong review điểm cao thường ngắn và lẫn giữa lời khen ("…chỉ có điều pin thấp"). Thứ hạng khía cạnh vẫn giữ nguyên, nên báo cáo tự động ở mức hệ thống dùng được để chỉ ra *khía cạnh nào cần cải thiện*. Không nên dùng nó để đếm chính xác.

## Tỷ lệ khen/chê theo khía cạnh (toàn tập)

| Khía cạnh | % review nhắc | Khen | Trung tính | Chê |
|---|---|---|---|---|
| GENERAL | 62.4% | 74.8% | 5.8% | 19.4% |
| PERFORMANCE | 53.1% | 54.6% | 9.2% | 36.1% |
| BATTERY | 46.2% | 56.7% | 9.7% | 33.5% |
| FEATURES | 34.0% | 29.8% | 7.6% | **62.6%** |
| CAMERA | 27.4% | 57.5% | 13.3% | 29.3% |
| PRICE | 26.0% | 29.4% | **55.3%** | 15.2% |
| SER&ACC | 25.7% | 70.0% | 5.3% | 24.7% |
| DESIGN | 17.6% | 72.5% | 5.7% | 21.9% |
| SCREEN | 12.0% | 53.8% | 6.4% | 39.8% |
| STORAGE | 1.2% | 66.7% | 11.4% | 21.9% |

FEATURES là khía cạnh duy nhất bị chê nhiều hơn khen (62.6%). Người dùng ít khi khen riêng tính năng, nhưng hay chê khi nó lỗi (ví dụ trong dữ liệu: loa nhỏ, nghe không rõ). PRICE chủ yếu là trung tính (55.3%), vì người dùng thường chỉ nêu giá ("mua 4tr") mà không đánh giá.

## Giới hạn

- **Tương quan, không phải nhân quả.** Hệ số âm nghĩa là "chê X đi kèm ít sao hơn", không chứng minh sửa X sẽ tăng sao.
- **Hồi quy tuyến tính trên thang 1–5** coi khoảng cách giữa các mức sao là bằng nhau và có thể dự đoán ngoài [1, 5]. Mục đích ở đây là *xếp hạng* khía cạnh, không phải dự đoán số sao. Hồi quy thứ bậc (ordinal) là hướng mở rộng.
- **Không có mã sản phẩm**, nên báo cáo "theo sản phẩm" chỉ làm được trên toàn tập.
- Góc nhìn "% chê theo từng mức sao" đã có trong `notebooks/01_eda.ipynb` (A), nên không lặp lại.
