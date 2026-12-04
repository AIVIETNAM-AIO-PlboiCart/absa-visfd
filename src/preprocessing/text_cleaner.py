"""Tiền xử lý văn bản bình luận tiếng Việt (module duy nhất của nhóm: B, C, D đều import từ đây).

Người viết: A.
- Cột `text` của gold luôn là văn bản GỐC; module chỉ thêm cột `text_norm` (và `text_segmented`
  khi bộ tách từ được chọn, quyết định #2 trong docs/format_spec.md).
- Lúc train và lúc suy luận (API/demo) phải gọi CÙNG hàm `preprocess_text`.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

from src.common.io import check_columns, check_values, read_gold
from src.common.labels import GOLD_COLUMNS

SPLITS = ("train", "val", "test")
PREPROCESSED_COLUMNS = GOLD_COLUMNS + ["text_norm"]


# Từ điển teencode xây từ tập train (gold_train.csv): mỗi từ đều đã xem ngữ cảnh trong dữ liệu;
# từ nào còn mơ hồ thì cố ý để ngoài từ điển hoặc xử lý bằng luật theo ngữ cảnh bên dưới.
# ("bt" và "kh" cũng mơ hồ nhưng được xử lý bằng _POST_RULES.)
# Chỉ thay NGUYÊN TỪ ("5k", "2kg", "a51" không bao giờ bị đụng tới).
DEFAULT_TEENCODE_MAP: dict[str, str] = {
    # phủ định: nhóm xuất hiện nhiều nhất, và là nhóm mà phần xử lý phủ định của rule-based dựa vào
    "ko": "không", "k": "không", "kg": "không", "hk": "không", "hok": "không",
    "hong": "không", "hông": "không", "khong": "không", "khog": "không", "khum": "không",
    # "được"
    "dc": "được", "đc": "được", "dk": "được", "đk": "được", "duoc": "được", "đuợc": "được",
    # đại từ, người
    "mk": "mình", "mik": "mình", "mih": "mình", "mjk": "mình",
    "mn": "mọi người", "m.n": "mọi người", "ae": "anh em", "ng": "người",
    "nv": "nhân viên", "e": "em",
    # từ thông dụng
    "vs": "với", "r": "rồi", "j": "gì", "z": "vậy", "ms": "mới",
    "cx": "cũng", "cg": "cũng", "cug": "cũng", "lun": "luôn", "wa": "quá", "qá": "quá",
    "trc": "trước", "ns": "nói", "nge": "nghe", "ntn": "như thế nào",
    "bth": "bình thường", "bthg": "bình thường", "bk": "biết", "bik": "biết",
    "chs": "chơi",
    # sản phẩm, thương hiệu
    "sp": "sản phẩm", "dt": "điện thoại", "đt": "điện thoại",
    "ss": "samsung", "ip": "iphone", "fb": "facebook", "wf": "wifi", "wed": "web",
    "lq": "liên quân", "ff": "free fire",
    "oke": "ok", "okie": "ok", "okk": "ok", "thik": "thích",
    # lỗi chính tả. Nguyên tắc: chỉ thêm khi (1) xuất hiện >= 8 lần trong train, (2) không phải từ đúng
    # (hoặc luôn rõ nghĩa trong ngữ cảnh bình luận điện thoại), (3) đã xem ngữ cảnh trong train.
    # KHÔNG sửa tự động bằng khoảng cách chỉnh sửa: "mất", "tin", "mau", "thông" là từ đúng.
    "bin": "pin", "xạc": "sạc", "rùi": "rồi", "nhưg": "nhưng", "wá": "quá",
    "androi": "android", "blutooth": "bluetooth",
}

# Luật cần ngữ cảnh, chạy TRƯỚC khi thay từ điển. Chỉ chạy khi dùng từ điển mặc định.
_CONTEXT_RULES: list[tuple[re.Pattern[str], str]] = [
    # "sd" = "sử dụng", trừ "thẻ sd" (thẻ SD, thuật ngữ về bộ nhớ): giữ nguyên.
    (re.compile(r"(?<!\w)(?<!thẻ )(?<!the )sd(?!\w)"), "sử dụng"),
    # "sài" = "xài" (820 ca trong train, đều là "dùng"); trừ "sài gòn" (địa danh): giữ nguyên.
    (re.compile(r"(?<!\w)sài(?! gòn)(?!\w)"), "xài"),
    # giá tiền viết tắt: "1tr", "3 tr", "8tr990" -> "1 triệu", "3 triệu", "8 triệu 990".
    # "9trieu" (thiếu dấu) cũng về "triệu".
    (re.compile(r"(?<=\d)\s?(?:tr|trieu)(?=\d)"), " triệu "),
    (re.compile(r"(?<=\d)\s?(?:tr|trieu)(?!\w)"), " triệu"),
]

# Luật chạy SAU khi thay từ điển (lúc này các từ phủ định đã thành "không").
# "bt" là "bình thường" khoảng 75% số ca trong train, và là "biết" khoảng 25%; các ca "biết" hầu như
# luôn đứng sau từ phủ định hoặc "chưa"/"mới" ("ko bt", "chưa bt", "mới bt"), hoặc đứng trước "là".
# "kh" là "không" khoảng 90% số ca; là "khách hàng" khi đứng sau "phục vụ", "hài lòng", "của"...
_POST_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<!\w)(không|chưa|chẳng|chả|mới) bt(?!\w)"), r"\1 biết"),
    (re.compile(r"(?<!\w)bt (là)(?!\w)"), r"biết \1"),
    (re.compile(r"(?<!\w)bt(?!\w)"), "bình thường"),
    (re.compile(r"(?<!\w)(phục vụ|phuc vụ|hài lòng|chăm sóc|hỗ trợ|của) kh(?!\w)"), r"\1 khách hàng"),
    (re.compile(r"(?<!\w)kh (có nhu cầu)(?!\w)"), r"khách hàng \1"),
    (re.compile(r"(?<!\w)kh(?!\w)"), "không"),
    # "ch" có thể là "CH Play", "cửa hàng", "cấu hình" hoặc "chưa". Chỉ đổi các ca rõ ràng là "chưa"
    # (đứng trước "được", "biết", "hết", "dùng"); mọi "ch" khác giữ nguyên.
    (re.compile(r"(?<!\w)ch (được|biết|hết|dùng)(?!\w)"), r"chưa \1"),
    (re.compile(r"(?<!\w)ch pit(?!\w)"), "chưa biết"),
    # "thui" = "thôi", trừ các cụm đúng nghĩa "tối thui" / "đen thui" (đen kịt).
    (re.compile(r"(?<!\w)(?<!tối )(?<!đen )thui(?!\w)"), "thôi"),
    # đại từ một chữ cái. Bỏ qua khi đứng sau chữ số hoặc trong "6.t", "t.gian", "m.n":
    # "4 m" là megapixel, không phải "mình".
    (re.compile(r"(?<!\w)(?<!\d\.)(?<!\d )m(?!\w)(?!\.\w)"), "mình"),
    (re.compile(r"(?<!\w)(?<!\d\.)t(?!\w)(?!\.\w)"), "tôi"),
    # "h": "bây h", "bao h", "10 h" -> giờ; "mua h qua" -> hôm qua; biểu tượng mạng "h+" và "chữ h" giữ nguyên.
    (re.compile(r"(?<!\w)h qua(?!\w)"), "hôm qua"),
    (re.compile(r"(?<!\w)(?<!chữ )h(?![\w+])(?!\s*(?:và|&)\s*h\+)"), "giờ"),
    # "v": 4 nghĩa. Thứ tự luật quan trọng: xử lý "v.v" trước "v" đứng một mình.
    # - "v.v", "v.v.v" (sau bước rút gọn, "v..v" / "v.v..." đã thành "v.v" / "v.v.") -> "vân vân".
    #   "v.v" = "vui vẻ" rất hiếm (1 ca trong train: "chúc a lun v.v") -> CHƯA xử lý, coi là "vân vân".
    (re.compile(r"(?<!\w)v(?:\.v)+(?!\w)"), "vân vân"),
    # - ":v" là emoticon: giữ nguyên. Viết tắt kiểu "c.v" (công việc, một chữ cái + "."): giữ nguyên.
    # - còn lại "v" đứng một mình -> "vậy" ("như v", "sao v", "f1 v mà", "tôi.v" thiếu dấu cách).
    (re.compile(r"(?<!\w)(?<!:)(?<!(?<!\w)\w\.)v(?!\w)"), "vậy"),
]

# Đồng nhất vị trí dấu thanh ở âm tiết mở "oa", "oe", "uy" (kết thúc từ): cùng một từ có hai cách viết
# ("hòa"/"hoà", "khỏe"/"khoẻ", "thủy"/"thuỳ"). Dữ liệu train dùng cả hai (khoảng 434 ca kiểu "hòa"
# so với 220 ca kiểu "hoà", và 4 bình luận trộn cả hai), nên TF-IDF coi chúng là hai từ khác nhau.
# Chọn kiểu "hòa" (dấu ở nguyên âm đầu): kiểu phổ biến hơn trong dữ liệu và là chuẩn chính tả.
# Chỉ đổi âm tiết MỞ: "toàn", "ngoài", "khoảng", "thoại" đã đúng một kiểu duy nhất nên không bị đụng.
# "quý", "quỳ" (qu + y) cũng giữ nguyên vì "u" lúc đó thuộc phụ âm đầu "qu".
_TONES = {
    "o": "òóỏõọ",
    "a": "àáảãạ",
    "e": "èéẻẽẹ",
    "u": "ùúủũụ",
    "y": "ỳýỷỹỵ",
}
_TONE_RULES: list[tuple[re.Pattern[str], dict[str, str], str]] = [
    # (mẫu "kiểu hoà", bảng đổi dấu từ nguyên âm sau sang nguyên âm trước, nguyên âm đứng sau)
    (re.compile(r"o([àáảãạ])(?![^\W\d_])"), dict(zip(_TONES["a"], _TONES["o"])), "a"),
    (re.compile(r"o([èéẻẽẹ])(?![^\W\d_])"), dict(zip(_TONES["e"], _TONES["o"])), "e"),
    (re.compile(r"(?<!q)u([ỳýỷỹỵ])(?![^\W\d_])"), dict(zip(_TONES["y"], _TONES["u"])), "y"),
]


def _unify_tone_marks(value: str) -> str:
    """Đưa dấu thanh của "oa", "oe", "uy" (âm tiết mở) về nguyên âm đầu: "hoà" -> "hòa"."""
    for pattern, table, tail in _TONE_RULES:
        value = pattern.sub(lambda m, t=table, c=tail: t[m.group(1)] + c, value)
    return value


_ZERO_WIDTH = re.compile(r"[\u200b-\u200f\ufeff]")
_WHITESPACE = re.compile(r"\s+")
_WORD = re.compile(r"[^\W_]+")
_LETTER_RUN = re.compile(r"([^\W\d_])\1{2,}")   # cùng một chữ cái lặp từ 3 lần trở lên
_PUNCT_RUN = re.compile(r"([!?.,;:])\1+")        # "!!!", "...", ",," ...


def _shrink_token(match: re.Match[str]) -> str:
    token = match.group(0)
    if any(ch.isdigit() for ch in token):
        return token                      # "03xxxx8602", "sss20ultra": giữ nguyên số điện thoại, tên máy có chữ số
    if len(token) >= 3 and len(set(token)) == 1:
        return token[:3]                  # tiếng cười "kkkkkk" -> "kkk"; KHÔNG được thành "k" (= "không")
    return _LETTER_RUN.sub(r"\1", token)  # "đẹpppp" -> "đẹp", "okkkk" -> "ok"


def _collapse_repeats(value: str) -> str:
    """Rút gọn chữ kéo dài và dấu câu lặp (đầu vào luôn đã là chữ thường)."""
    value = _WORD.sub(_shrink_token, value)
    return _PUNCT_RUN.sub(r"\1", value)


def _compile_mapping(mapping: Mapping[str, str]) -> tuple[re.Pattern[str] | None, dict[str, str]]:
    normalized = {
        unicodedata.normalize("NFC", str(source)).lower():
        unicodedata.normalize("NFC", str(target)).lower()
        for source, target in mapping.items()
    }
    if not normalized:
        return None, normalized

    # Chỉ khớp nguyên từ; khóa dài xếp trước để "ko" không bị "k" ăn mất.
    keys = sorted(normalized, key=len, reverse=True)
    alternatives = "|".join(re.escape(key) for key in keys)
    pattern = re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", flags=re.IGNORECASE)
    return pattern, normalized


# Từ điển mặc định chỉ compile MỘT lần; từ điển riêng (teencode_map) thì compile mỗi lần gọi.
_DEFAULT_COMPILED = _compile_mapping(DEFAULT_TEENCODE_MAP)


def normalize_text(
    text: str,
    teencode_map: Mapping[str, str] | None = None,
    *,
    collapse_repeats: bool = True,
) -> str:
    """Chuẩn hóa thận trọng, không bỏ dấu tiếng Việt.

    Giữ nguyên emoji và từ phủ định. Unicode được đưa về NFC và dấu thanh ở "oa/oe/uy" được
    đồng nhất về một kiểu ("hoà" -> "hòa", "khoẻ" -> "khỏe", "thuỳ" -> "thùy"); hàm này không
    khôi phục dấu bị thiếu trong văn bản gốc.

    collapse_repeats=True (mặc định) còn rút gọn chữ kéo dài ("đẹppppp" -> "đẹp"; chỉ xử lý
    chuỗi lặp từ 3 chữ trở lên, bỏ qua token có chữ số; token chỉ gồm MỘT chữ lặp như
    "kkkkkk" thành "kkk") và dấu câu lặp ("!!!" -> "!", "..." -> ".").
    Bước này chạy TRƯỚC từ điển teencode, nên "koooo" thành "không".
    """
    if not isinstance(text, str):
        raise TypeError(f"text phải là chuỗi, nhận được {type(text).__name__}")

    pattern, normalized_mapping = (
        _DEFAULT_COMPILED if teencode_map is None else _compile_mapping(teencode_map)
    )

    value = unicodedata.normalize("NFC", text)
    value = _ZERO_WIDTH.sub("", value).lower()
    value = _unify_tone_marks(value)
    if collapse_repeats:
        value = _collapse_repeats(value)
    if teencode_map is None:
        for rule, replacement in _CONTEXT_RULES:
            value = rule.sub(replacement, value)
    if pattern is not None:
        value = pattern.sub(
            lambda match: normalized_mapping[match.group(0).lower()], value
        )
    if teencode_map is None:
        for rule, replacement in _POST_RULES:
            value = rule.sub(replacement, value)
    return _WHITESPACE.sub(" ", value).strip()


def segment_text(text: str) -> str:
    """Chỗ để trống cho bộ tách từ tiếng Việt (chưa viết).

    Thay phần này sau khi A và C thống nhất bộ tách từ và thư viện đi kèm (quyết định #2).
    Cố ý báo lỗi để văn bản CHƯA tách từ không bị nhầm là đầu vào sẵn sàng cho PhoBERT.
    """
    raise NotImplementedError(
        "Chưa viết bộ tách từ: chờ A và C thống nhất công cụ (quyết định #2)."
    )


def preprocess_text(
    text: str,
    *,
    segment: bool = False,
    teencode_map: Mapping[str, str] | None = None,
    collapse_repeats: bool = True,
) -> str:
    """Điểm vào duy nhất để xử lý MỘT bình luận: dùng cho dữ liệu train, API và demo.

    segment=False -> văn bản đã chuẩn hóa (TF-IDF, ViSoBERT, rule-based).
    segment=True  -> chuẩn hóa rồi tách từ (PhoBERT); báo lỗi cho tới khi segment_text được viết.
    """
    value = normalize_text(text, teencode_map=teencode_map, collapse_repeats=collapse_repeats)
    return segment_text(value) if segment else value


def preprocess_dataframe(
    df: pd.DataFrame,
    text_col: str = "text",
    *,
    teencode_map: Mapping[str, str] | None = None,
    collapse_repeats: bool = True,
    include_segmented: bool = False,
) -> pd.DataFrame:
    """Trả về bản sao có thêm cột text_norm (và text_segmented nếu bật include_segmented).

    Mọi cột đầu vào (id, số sao, nhãn...) giữ nguyên.
    DataFrame gốc và file gold không bao giờ bị sửa.
    """
    if text_col not in df.columns:
        raise KeyError(f"Thiếu cột văn bản: {text_col}")

    result = df.copy()
    result["text_norm"] = result[text_col].map(
        lambda value: normalize_text(
            value, teencode_map=teencode_map, collapse_repeats=collapse_repeats
        )
    )

    if include_segmented:
        result["text_segmented"] = result["text_norm"].map(segment_text)

    return result


def write_preprocessed_splits(
    gold_dir: str | Path,
    out_dir: str | Path,
    splits: Iterable[str] = SPLITS,
) -> list[Path]:
    """Đọc gold_<split>.csv trong gold_dir, ghi preprocessed_<split>.csv vào out_dir.

    File ra = mọi cột của gold (text gốc giữ nguyên) + cột text_norm.
    File gold KHÔNG bị sửa. Trả về danh sách file đã ghi.
    """
    gold_dir, out_dir = Path(gold_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for split in splits:
        gold = read_gold(gold_dir / f"gold_{split}.csv")   # kiểm tra format trước khi xử lý
        out_path = out_dir / f"preprocessed_{split}.csv"
        preprocess_dataframe(gold).to_csv(
            out_path, index=False, encoding="utf-8", lineterminator="\n"
        )
        written.append(out_path)
    return written

def read_preprocessed(path: str | Path) -> pd.DataFrame:
    """Đọc file preprocessed_<split>.csv, kiểm tra format như read_gold (cột gold + text_norm).

    Dùng hàm này thay cho pd.read_csv trơn: đọc mọi cột dạng chuỗi, giữ "none" nguyên là chuỗi
    (không thành NaN), báo lỗi nếu sai cột, id trùng hoặc nhãn ngoài tập hợp lệ.
    (read_gold không dùng được ở đây vì file này có thêm cột text_norm.)
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    check_columns(df, PREPROCESSED_COLUMNS, path)
    check_values(df, path)
    return df
