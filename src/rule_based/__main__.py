"""Chạy thử một bình luận:  python -m src.rule_based "Màn hình đẹp nhưng pin tụt nhanh" """
import argparse

from src.common.console import setup_console
from src.common.labels import ASPECT_VI, NONE, SENTIMENT_VI

from . import predict_text


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description="Rule-based ABSA cho một bình luận")
    p.add_argument("text", help="bình luận tiếng Việt (đặt trong dấu ngoặc kép)")
    args = p.parse_args()

    result = {a: s for a, s in predict_text(args.text).items() if s != NONE}
    if not result:
        print("Không tìm thấy khía cạnh nào.")
    for aspect, sentiment in result.items():
        print(f"{ASPECT_VI[aspect]:<20} {SENTIMENT_VI[sentiment]}")


if __name__ == "__main__":
    main()
