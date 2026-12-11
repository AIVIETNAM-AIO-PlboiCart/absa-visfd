"""Chạy LLM với một prompt trên tập con và ghi file pred.

Cách gọi (từ gốc repo):
    python -m src.llm.predict --prompt zeroshot --provider gemini            # 100 id của val
    python -m src.llm.predict --prompt zeroshot --provider gemini --limit 5  # thử 5 câu trước

Output: predictions/pred_llm_<prompt>_<split>.csv (chỉ chứa id của tập con).
Câu trả lời thô được lưu ở results/llm_raw/ (không commit). Chạy lại lệnh sẽ dùng lại câu đã có
và chỉ gọi API cho câu còn thiếu, nên bị ngắt giữa chừng hoặc dính giới hạn API thì cứ chạy lại.

Theo src/llm/README.md: thiết kế/thử prompt chỉ trên val. Split test cần thêm --final và chỉ chạy
một lần cuối dự án.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from src.common.config import get_path
from src.common.console import setup_console
from src.common.io import read_gold, write_pred
from src.common.labels import ASPECTS, NONE

from .backends import PROVIDERS, LLMCall, make_llm
from .parse import parse_response

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
SUBSET_FILES = {"val": "llm_subset_val_ids.txt", "test": "llm_subset_ids.txt"}


def load_prompt(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.txt"
    if not path.exists():
        have = sorted(p.stem for p in PROMPTS_DIR.glob("*.txt"))
        raise SystemExit(f"Không có prompt '{name}'. Các prompt hiện có: {have}")
    return path.read_text(encoding="utf-8").strip()


def load_ids(split: str, ids_file: str | None) -> list[str] | None:
    """Danh sách id cần chạy. None = cả split (chỉ khi người dùng ghi --ids all)."""
    if ids_file == "all":
        return None
    path = Path(ids_file) if ids_file else get_path("splits_dir") / SUBSET_FILES[split]
    if not path.exists():
        raise SystemExit(
            f"Chưa có file {path}.\n"
            "Leader sinh file này bằng: python scripts/make_llm_subset.py (cần gold_*.csv trước)."
        )
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_cache(path: Path) -> dict[str, str]:
    cache: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cache[rec["id"]] = rec["raw"]
    return cache


def call_with_retry(llm: LLMCall, system: str, text: str, tries: int = 6) -> str:
    """Gọi LLM, lỗi (vd. 429 quá giới hạn, 503) thì chờ 5, 10, 20, 40, 60 giây rồi thử lại."""
    for attempt in range(tries):
        try:
            return llm(system, text)
        except Exception as e:  # noqa: BLE001  mỗi SDK có lớp lỗi riêng
            if attempt == tries - 1:
                raise
            wait = min(60, 5 * 2 ** attempt)
            print(f"  lỗi API ({type(e).__name__}: {str(e)[:120]}), thử lại sau {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise AssertionError("unreachable")


def run(data: pd.DataFrame, llm: LLMCall, system: str, cache_path: Path,
        sleep: float = 0.0) -> tuple[pd.DataFrame, Counter]:
    """Gọi LLM cho từng dòng chưa có trong cache, rồi parse toàn bộ. Trả (pred, thống kê)."""
    cache = _read_cache(cache_path)
    todo = data[~data["id"].isin(cache)]
    stats: Counter = Counter(cached=len(data) - len(todo))
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    with open(cache_path, "a", encoding="utf-8") as f:
        for i, (rid, text) in enumerate(zip(todo["id"], todo["text"]), 1):
            try:
                raw = call_with_retry(llm, system, text)
            except Exception as e:  # noqa: BLE001
                stats["api_error"] += 1
                print(f"[{rid}] bỏ qua, lỗi API: {e}", file=sys.stderr)
                continue
            cache[rid] = raw
            f.write(json.dumps({"id": rid, "raw": raw}, ensure_ascii=False) + "\n")
            f.flush()
            stats["called"] += 1
            print(f"\r  đã gọi {i}/{len(todo)}", end="", flush=True)
            if sleep:
                time.sleep(sleep)
    if len(todo):
        print()

    rows = []
    for rid in data["id"]:
        if rid not in cache:
            continue
        labels, warns = parse_response(cache[rid])
        if warns:
            stats["parse_warning"] += 1
            print(f"[{rid}] cảnh báo parse: {'; '.join(warns)}", file=sys.stderr)
        rows.append({"id": rid, **labels})
    pred = pd.DataFrame(rows, columns=["id"] + ASPECTS)
    return pred, stats


def main(argv=None) -> None:
    setup_console()
    p = argparse.ArgumentParser(description="LLM zero-shot/few-shot, ghi file dự đoán")
    p.add_argument("--prompt", default="zeroshot", help="tên file trong src/llm/prompts/ (bỏ .txt)")
    p.add_argument("--provider", default="gemini", choices=PROVIDERS)
    p.add_argument("--model", default=None, help="tên model; bỏ trống = mặc định của provider")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--ids", default=None,
                   help="file id; mặc định là tập con LLM của split; ghi 'all' để chạy cả split")
    p.add_argument("--limit", type=int, default=None, help="chỉ chạy N câu đầu (để thử)")
    p.add_argument("--sleep", type=float, default=0.0,
                   help="nghỉ N giây giữa hai lần gọi (Gemini miễn phí: đặt 4-6 để khỏi dính giới hạn)")
    p.add_argument("--final", action="store_true", help="bắt buộc khi --split test (chạy một lần cuối)")
    args = p.parse_args(argv)

    if args.split == "test" and not args.final:
        sys.exit("Split test chỉ chạy một lần cuối dự án. Nếu đúng là lần đó, thêm --final.")

    system = load_prompt(args.prompt)
    data = read_gold(get_path("processed_dir") / f"gold_{args.split}.csv")[["id", "text"]]
    ids = load_ids(args.split, args.ids)
    if ids is not None:
        unknown = sorted(set(ids) - set(data["id"]))
        if unknown:
            sys.exit(f"{len(unknown)} id không có trong gold_{args.split}.csv, ví dụ {unknown[:3]}")
        data = data[data["id"].isin(ids)]
    if args.limit:
        data = data.head(args.limit)

    llm, model = make_llm(args.provider, args.model)
    safe_model = "".join(c if c.isalnum() or c in "-._" else "_" for c in model)
    # Hash nội dung prompt nằm trong tên file cache: sửa prompt thì không dùng nhầm câu trả lời cũ
    tag = hashlib.sha1(system.encode("utf-8")).hexdigest()[:8]
    cache_path = (get_path("results_dir") / "llm_raw"
                  / f"{args.prompt}-{tag}_{args.split}_{args.provider}_{safe_model}.jsonl")
    print(f"Prompt={args.prompt} | {args.provider}/{model} | {len(data)} bình luận ({args.split})")

    start = time.perf_counter()
    pred, stats = run(data, llm, system, cache_path, sleep=args.sleep)
    elapsed = time.perf_counter() - start

    print(f"Gọi API: {stats['called']} | dùng lại từ cache: {stats['cached']} | "
          f"lỗi API: {stats['api_error']} | câu trả lời phải sửa khi parse: {stats['parse_warning']}")
    if stats["called"]:
        print(f"{elapsed / stats['called']:.2f} s/bình luận")

    missing = len(data) - len(pred)
    if missing:
        sys.exit(f"Còn {missing} bình luận chưa có câu trả lời. Chạy lại đúng lệnh này để gọi tiếp "
                 "(câu đã xong không bị gọi lại). Chưa ghi file pred.")

    if args.limit:
        print(f"Chạy thử {args.limit} câu, KHÔNG ghi file pred. Kết quả:")
        for (rid, text), (_, row) in zip(data[["id", "text"]].values, pred.iterrows()):
            found = {a: row[a] for a in ASPECTS if row[a] != NONE}
            print(f"- {rid}: {text[:80]}\n    -> {found or 'không có khía cạnh'}")
        return

    out = get_path("predictions_dir") / f"pred_llm_{args.prompt}_{args.split}.csv"
    write_pred(pred, out)
    n_aspects = int((pred[ASPECTS] != NONE).to_numpy().sum())
    print(f"Đã ghi: {out} ({len(pred)} dòng, {n_aspects} cặp khía cạnh-cảm xúc)")
    if args.split == "test":
        print("Lưu ý: KHÔNG tự chấm test. Leader chấm một lần cuối dự án.")
        return
    ids_arg = "" if args.ids == "all" else f" --ids {args.ids or 'data/splits/' + SUBSET_FILES['val']}"
    print("Chấm điểm:\n"
          f"  python evaluate.py --gold data/processed/gold_val.csv "
          f"--pred predictions/{out.name} --name llm_{args.prompt}_val{ids_arg}")

if __name__ == "__main__":
    main()
