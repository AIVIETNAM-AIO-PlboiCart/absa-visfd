"""Tải UIT-ViSFD và sinh data/processed/gold_{train,val,test}.csv.

Người viết: A.   Reviewer: Leader.
Đặc tả: docs/format_spec.md (mục 2, 3, 5) + docs/specs/2026-11-23-thiet-ke-repo-absa.md mục 5.4.

Chạy:  python scripts/download_data.py
Test:  pytest tests/test_download_data.py   (test tự bỏ qua cho tới khi parse_label được viết)

Các bước cần làm:
  1. Tải 3 file từ nguồn gốc github.com/LuongPhan/UIT-ViSFD vào data/raw/
     (get_path("raw_dir")). Nếu không tải được: dùng bản HF `visolex/ViSFD`, tách split theo cột `type`.
  2. Kiểm tra số dòng: train 7786, dev 1112, test 2224 (EXPECTED_ROWS). Sai -> dừng, báo lỗi.
  3. Chuyển nhãn từng dòng bằng parse_label(); sinh id bằng make_id(); split `dev` đổi tên thành `val`.
  4. Ghi bằng src.common.io.write_gold (tự kiểm tra format). text là văn bản GỐC, không tiền xử lý.
  5. In thống kê: số nhãn mỗi khía cạnh, số bình luận chỉ có OTHERS,
     số trường hợp một khía cạnh có 2 cảm xúc (để Leader chốt quy tắc — format_spec mục 6).
"""
from __future__ import annotations

import sys
import re
from pathlib import Path
import io
import pandas as pd
import urllib.request
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.config import get_path  # noqa: E402,F401
from src.common.console import setup_console  # noqa: E402
from src.common.io import write_gold  # noqa: E402,F401
from src.common.labels import ASPECTS, GOLD_COLUMNS, NONE, SENTIMENTS  # noqa: E402,F401

EXPECTED_ROWS = {"train": 7786, "dev": 1112, "test": 2224}
SPLIT_RENAME = {"train": "train", "dev": "val", "test": "test"}

TAG_RE = re.compile(r"\{([^{}]*)\}")
# Cả chuỗi nhãn phải là một hoặc nhiều "{...};" (cho phép khoảng trắng xen giữa).
# Dùng fullmatch: chữ rác, thiếu ngoặc, thiếu ";" hay chuỗi rỗng đều bị từ chối.
LABEL_RE = re.compile(r"\s*(?:\{[^{}]*\}\s*;\s*)+")

RAW_URL = "https://github.com/LuongPhan/UIT-ViSFD/raw/main/UIT-ViSFD.zip"
RAW_FILES = {"train": "Train.csv", "dev": "Dev.csv", "test": "Test.csv"}
# Các cột convert_split đọc từ file raw (file gốc còn có index, date_time: không bắt buộc).
RAW_COLUMNS = ["comment", "n_star", "label"]

# Dự phòng: bản gộp 3 split, ghim theo commit để ai tải cũng ra cùng file.
# Đã đối chiếu: comment/n_star/date_time/label và thứ tự dòng trùng 100% với bản GitHub.
HF_REVISION = "7923cbb5dd0ae95d8016828accceb70e4a22daa5"
HF_URL = f"https://huggingface.co/datasets/visolex/ViSFD/resolve/{HF_REVISION}/ViSFD.csv"


def make_id(split: str, row_number: int) -> str:
    """row_number: thứ tự dòng trong file gốc, ĐẾM TỪ 1 (dòng dữ liệu đầu tiên = 1).

    >>> make_id("val", 1)
    'val_00001'
    """
    return f"{split}_{row_number:05d}"


class ConflictError(ValueError):
    "Một khía cạnh có 2 cảm xúc khác nhau trong cùng bình luận."


def parse_label(label: str) -> tuple[dict[str, str], bool]:
    """Chuyển nhãn gốc sang dict 10 khía cạnh + cờ has_others.

    >>> parse_label("{SCREEN#Positive};{CAMERA#Negative};{OTHERS};")
    ({'SCREEN': 'positive', 'CAMERA': 'negative', 'FEATURES': 'none', ...}, True)

    Quy tắc (format_spec mục 2):
      - Positive/Negative/Neutral -> chữ thường; khía cạnh không xuất hiện -> "none".
      - {OTHERS} bị bỏ, chỉ bật cờ has_others = True.
      - Khía cạnh hoặc cảm xúc lạ -> raise ValueError (KHÔNG bỏ qua âm thầm).
      - Cả chuỗi phải đúng dạng "{...};{...};" -> chữ rác, thiếu ngoặc, thiếu ";",
        chuỗi rỗng đều raise ValueError (không để nhãn lỗi thành toàn "none").
      - Một khía cạnh có 2 cảm xúc khác nhau: CHƯA CHỐT -> tạm thời raise ValueError
        để đếm số trường hợp; Leader chốt quy tắc sau khi có số liệu.
    """
    if not isinstance(label, str):
        raise ValueError(f"label không phải là chuỗi: {label!r}")
    if not LABEL_RE.fullmatch(label):
        raise ValueError(f"Nhãn sai định dạng (phải là dãy '{{...}};'): {label!r}")

    result = {aspect: NONE for aspect in ASPECTS}
    has_others = False

    for tag in TAG_RE.findall(label):
        if tag == "OTHERS":
            has_others = True
            continue

        if "#" not in tag:
            raise ValueError(f"Tag sai dạng (thiếu #): {tag!r}")

        aspect, sentiment = tag.split("#", 1)
        sentiment = sentiment.lower()

        if aspect not in result:
            raise ValueError(f"Khía cạnh lạ: {aspect!r}")
        if sentiment not in SENTIMENTS:
            raise ValueError(f"Cảm xúc lạ: {sentiment!r}")
        if result[aspect] not in (NONE, sentiment):
            raise ConflictError(f"{aspect} có 2 cảm xúc: {result[aspect]} và {sentiment}")

        result[aspect] = sentiment

    return (result, has_others)


class DownloadError(RuntimeError):
    "Không lấy được dữ liệu từ một nguồn (lỗi mạng, file hỏng, thiếu file)."


def _http_get(url: str) -> bytes:
    print(f"Đang tải {url} ...")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read()
    except OSError as e:
        raise DownloadError(f"không tải được {url} ({e})") from e


def fetch_github(raw_dir: Path) -> None:
    """Nguồn chính: zip gốc trên GitHub, giải nén Train/Dev/Test.csv vào raw_dir."""
    data = _http_get(RAW_URL)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            files = {}
            for name in RAW_FILES.values():
                member = next((m for m in zf.namelist() if Path(m).name == name), None)
                if member is None:
                    raise DownloadError(f"không thấy {name} trong file zip")
                files[name] = zf.read(member)
    except zipfile.BadZipFile as e:
        raise DownloadError(f"file zip hỏng ({e})") from e

    # Chỉ ghi khi đã đọc đủ 3 file, tránh để raw_dir thiếu file.
    for name, content in files.items():
        (raw_dir / name).write_bytes(content)
    print(f"Đã giải nén {len(files)} file vào {raw_dir}")


def split_hf_frame(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Tách file ViSFD.csv (gộp 3 split) thành {"train", "dev", "test"} giống file gốc.

    - Lọc theo cột `type`, sắp theo `index` để giữ thứ tự dòng (id phụ thuộc thứ tự này).
    - Bỏ cột `dataset`, `type`; đánh lại `index` từ 0 trong mỗi split như file GitHub
      (bản HF đánh số liên tục: dev bắt đầu từ 7786, test từ 8898).
    """
    unknown = set(df["type"]) - set(RAW_FILES)
    if unknown:
        raise DownloadError(f"cột type có giá trị lạ: {sorted(unknown)}")
    if df["index"].duplicated().any():
        raise DownloadError("cột index bị trùng")

    out = {}
    for split in RAW_FILES:
        part = df[df["type"] == split].sort_values("index", kind="stable")
        part = part.drop(columns=["dataset", "type"]).reset_index(drop=True)
        part["index"] = range(len(part))
        out[split] = part
    return out


def fetch_hf(raw_dir: Path) -> None:
    """Nguồn dự phòng: bản gộp `visolex/ViSFD` trên Hugging Face (ghim theo commit)."""
    data = _http_get(HF_URL)
    try:
        df = pd.read_csv(io.BytesIO(data))
    except (ValueError, pd.errors.ParserError) as e:
        raise DownloadError(f"không đọc được ViSFD.csv ({e})") from e
    missing = {"dataset", "type", "index", "comment", "n_star", "label"} - set(df.columns)
    if missing:
        raise DownloadError(f"ViSFD.csv thiếu cột {sorted(missing)}")

    parts = split_hf_frame(df)
    for split, part in parts.items():
        part.to_csv(raw_dir / RAW_FILES[split], index=False, encoding="utf-8")
    print(f"Đã tách {len(parts)} split từ bản Hugging Face vào {raw_dir}")


def download_raw(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)

    if all((raw_dir / name).exists() for name in RAW_FILES.values()):
        return

    try:
        fetch_github(raw_dir)
        return
    except DownloadError as e:
        print(f"Nguồn GitHub lỗi: {e}. Chuyển sang bản Hugging Face (visolex/ViSFD).")
        github_error = e

    try:
        fetch_hf(raw_dir)
    except DownloadError as e:
        raise SystemExit(
            f"Không tải được dữ liệu từ cả 2 nguồn.\n  GitHub: {github_error}\n  Hugging Face: {e}\n"
            "Kiểm tra kết nối mạng."
        )


def load_raw(raw_dir: Path, split: str) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / RAW_FILES[split])
    # Kiểm tra cột trước: thiếu cột thì convert_split sẽ lỗi khó hiểu (AttributeError).
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(
            f"{RAW_FILES[split]}: thiếu cột {missing}. Có: {list(df.columns)}"
        )
    if len(df) != EXPECTED_ROWS[split]:
        raise SystemExit(f"{split}: chỉ có {len(df)} dòng, phải có {EXPECTED_ROWS[split]}!")
    return df


def convert_split(df: pd.DataFrame, split: str):
    out_split = SPLIT_RENAME[split]

    rows = []
    conflict_ids = []

    for idx, row in enumerate(df.itertuples(index=False), start=1):
        row_id = make_id(out_split, idx)
        try:
            aspects, has_others = parse_label(row.label)
        except ConflictError:
            conflict_ids.append(row_id)
            continue

        rec = {
            "id": row_id,
            "text": row.comment,
            "n_star": row.n_star,
            "has_others": int(has_others),
        }
        for a in ASPECTS:
            rec[a] = aspects[a]
        rows.append(rec)

    # Khai báo sẵn cột: nếu mọi dòng đều conflict (rows rỗng) vẫn có đủ cột,
    # tránh KeyError ở print_stats trước khi main() kịp báo lỗi xung đột.
    return pd.DataFrame(rows, columns=GOLD_COLUMNS), conflict_ids


def print_stats(split: str, gold: pd.DataFrame, conflict_ids: list) -> None:
    print(f"\n=== {SPLIT_RENAME[split]} ({len(gold)} dòng) ===")
    # Tiêu đề và số liệu cùng sinh từ SENTIMENTS: không gõ tay tên nhãn, luôn cùng thứ tự.
    print(f"Số nhãn mỗi khía cạnh ({' / '.join(SENTIMENTS)}):")
    for a in ASPECTS:
        c = gold[a].value_counts()
        counts = " / ".join(f"{c.get(s, 0):5d}" for s in SENTIMENTS)
        print(f"  {a:12s} {counts}")
    only_others = int(((gold["has_others"] == 1) & (gold[ASPECTS] == NONE).all(axis=1)).sum())
    print(f"Bình luận chỉ có OTHERS: {only_others}")
    print(f"Khía cạnh có 2 cảm xúc khác nhau: {len(conflict_ids)} {conflict_ids[:5]}")


def main() -> None:
    setup_console()
    raw_dir = get_path("raw_dir")
    processed_dir = get_path("processed_dir")

    download_raw(raw_dir)

    results, total_conflicts = {}, 0
    for split in RAW_FILES:
        df = load_raw(raw_dir, split)
        gold, conflict_ids = convert_split(df, split)
        print_stats(split, gold, conflict_ids)
        total_conflicts += len(conflict_ids)
        results[split] = gold

    if total_conflicts:
        raise SystemExit(
            f"\nCó {total_conflicts} dòng xung dột nhãn."
        )

    processed_dir.mkdir(parents=True, exist_ok=True)
    for split, gold in results.items():
        write_gold(gold, processed_dir / f"gold_{SPLIT_RENAME[split]}.csv")
    print(f"\nĐã ghi 3 file gold vào {processed_dir}")


if __name__ == "__main__":
    main()
