"""Thử LLM trên một bình luận (không cần dữ liệu gold):
    python -m src.llm "Màn hình đẹp nhưng pin tụt nhanh" --provider gemini
"""
import argparse

from src.common.console import setup_console
from src.common.labels import ASPECT_VI, NONE, SENTIMENT_VI

from .backends import PROVIDERS, make_llm
from .parse import parse_response
from .predict import load_prompt


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description="LLM ABSA cho một bình luận")
    p.add_argument("text", help="bình luận tiếng Việt (đặt trong dấu ngoặc kép)")
    p.add_argument("--prompt", default="zeroshot")
    p.add_argument("--provider", default="gemini", choices=PROVIDERS)
    p.add_argument("--model", default=None)
    args = p.parse_args()

    llm, model = make_llm(args.provider, args.model)
    raw = llm(load_prompt(args.prompt), args.text)
    labels, warns = parse_response(raw)
    print(f"[{args.provider}/{model}] trả lời thô: {raw}")
    for w in warns:
        print(f"cảnh báo: {w}")
    found = {a: s for a, s in labels.items() if s != NONE}
    if not found:
        print("Không tìm thấy khía cạnh nào.")
    for aspect, sentiment in found.items():
        print(f"{ASPECT_VI[aspect]:<20} {SENTIMENT_VI[sentiment]}")


if __name__ == "__main__":
    main()
