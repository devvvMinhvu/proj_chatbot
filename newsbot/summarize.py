"""Article summaries with the configured backend (``summarizer.backend``: llm | vit5 | lead)."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterator

from newsbot.config import get_settings
from newsbot.sentences import split_sentences

SYSTEM_PROMPT = (
    "Bạn là biên tập viên báo chí tiếng Việt. Tóm tắt trung thực bài báo được cung cấp: "
    "chỉ dùng thông tin có trong bài, giữ nguyên tên riêng, con số, thời gian và mức độ chắc chắn "
    "(\"dự kiến\", \"khoảng\"...). Không thêm nhận xét, không mở đầu bằng \"Bài báo nói về\"."
)


def _truncate_words(text: str, limit: int) -> str:
    words = text.split()
    return text if len(words) <= limit else " ".join(words[:limit]) + " …"


def summary_messages(title: str, body: str, sentences: int) -> list[dict[str, str]]:
    cfg = get_settings().summarizer
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"Tiêu đề: {title}\n\nNội dung:\n{_truncate_words(body, cfg.max_input_words)}\n\n"
            f"Viết bản tóm tắt dài đúng {sentences} câu, thành một đoạn văn."
        )},
    ]


@lru_cache(maxsize=1)
def _vit5():
    from newsbot.summarizers.abstractive import Seq2SeqSummarizer

    return Seq2SeqSummarizer(get_settings().summarizer.vit5_model, name="vit5", max_input_tokens=1024,
                             local_files_only=False)


def summarize(title: str, body: str, sentences: int | None = None) -> str:
    return "".join(stream_summary(title, body, sentences))


def stream_summary(title: str, body: str, sentences: int | None = None) -> Iterator[str]:
    cfg = get_settings().summarizer
    sentences = sentences or cfg.sentences
    body = (body or "").strip()
    if not body:
        return
    if cfg.backend == "lead":
        yield " ".join(split_sentences(body)[:sentences])
    elif cfg.backend == "vit5":
        yield _vit5().summarize(body)
    elif cfg.backend == "llm":
        from newsbot.llm import get_llm

        yield from get_llm().stream(summary_messages(title, body, sentences))
    else:
        raise ValueError(f"Unknown summarizer.backend {cfg.backend!r}")
