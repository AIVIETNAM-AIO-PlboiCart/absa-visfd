"""Gọi LLM qua SDK chính thức của từng nhà cung cấp. Mỗi backend là một hàm
`call(system_prompt, user_text) -> str` (chuỗi trả lời thô của model).

API key đọc từ .env: ưu tiên biến riêng của nhà cung cấp, không có thì dùng LLM_API_KEY.
    gemini    : GEMINI_API_KEY    (lấy miễn phí tại https://aistudio.google.com/apikey)
    anthropic : ANTHROPIC_API_KEY
    openai    : OPENAI_API_KEY

SDK chỉ import khi dùng, nên chỉ cần cài SDK của nhà cung cấp mình chọn:
    pip install google-genai   |   pip install anthropic   |   pip install openai
"""
from __future__ import annotations

import os
from typing import Callable

from src.common.config import get_secret  # noqa: F401  (nạp .env khi import)

LLMCall = Callable[[str, str], str]

PROVIDERS = ["gemini", "anthropic", "openai"]

# Model mặc định cho từng nhà cung cấp; đổi bằng --model.
DEFAULT_MODELS = {
    "gemini": "gemini-flash-latest",   # alias luôn trỏ tới bản Flash mới nhất
    "anthropic": "claude-opus-5-5",
    "openai": "gpt-5-mini",
}

_KEY_ENV = {"gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


def _api_key(provider: str) -> str:
    key = os.environ.get(_KEY_ENV[provider]) or os.environ.get("LLM_API_KEY")
    if not key:
        raise RuntimeError(
            f"Thiếu API key. Mở file .env và điền {_KEY_ENV[provider]}=... (hoặc LLM_API_KEY=...)."
        )
    return key


def _gemini(model: str) -> LLMCall:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=_api_key("gemini"))

    def call(system: str, text: str) -> str:
        resp = client.models.generate_content(
            model=model,
            contents=text,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=0,
                response_mime_type="application/json",
            ),
        )
        return resp.text or ""

    return call


def _anthropic(model: str) -> LLMCall:
    import anthropic

    client = anthropic.Anthropic(api_key=_api_key("anthropic"))

    def call(system: str, text: str) -> str:
        resp = client.beta.messages.create(
            model=model,
            max_tokens=2048,
            system=system,
            messages=[{"role": "user", "content": text}],
            output_config={"effort": "low"},  # bài phân loại ngắn, không cần suy nghĩ lâu
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",              # model từ chối thì API tự chạy lại bằng model dự phòng
        )
        if resp.stop_reason == "refusal":
            return ""
        return "".join(b.text for b in resp.content if b.type == "text")

    return call


def _openai(model: str) -> LLMCall:
    from openai import OpenAI

    client = OpenAI(api_key=_api_key("openai"))

    def call(system: str, text: str) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": text}],
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content or ""

    return call


def make_llm(provider: str, model: str | None = None) -> tuple[LLMCall, str]:
    """Trả (hàm gọi LLM, tên model thật sự dùng)."""
    if provider not in PROVIDERS:
        raise ValueError(f"provider phải là một trong {PROVIDERS}")
    model = model or DEFAULT_MODELS[provider]
    factory = {"gemini": _gemini, "anthropic": _anthropic, "openai": _openai}[provider]
    return factory(model), model
