"""Bộ điều phối ý định cho trợ lý đọc báo.

- greeting / introduction: trả lời trực tiếp.
- topic_search: lọc bài báo theo 5 chuyên mục chính (Thời sự, Kinh tế, Công nghệ, Giải trí, Thể thao).
- latest_topic_search: tìm bài báo mới nhất theo từ khóa chủ đề và khoảng thời gian.
- latest_news: danh sách bài báo mới nhất theo thời gian đăng.
- semantic_search: tìm kiếm kết hợp từ khóa và ngữ nghĩa.
- summarization: tóm tắt nội dung bài báo.
- article_detail: hiển thị toàn văn bài báo.
- question_answering: hỏi đáp dựa trên nội dung bài báo, hỗ trợ lịch sử hội thoại.
- text_classification: phân loại chuyên mục cho bài báo hoặc đoạn văn bản.
- recommendation: gợi ý bài viết tương tự hoặc phù hợp với mối quan tâm của người đọc.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from functools import lru_cache
import re
import unicodedata
from typing import Any

from config import CATEGORY_DISPLAY, SOURCE_DISPLAY
from database.db import Article, SessionLocal
from database.repository import (
    get_archive_date_range,
    get_article_content,
    get_latest_articles,
    search_latest_topic_articles,
    search_topic_articles,
)
from nlp.conversation_state import ConversationState, ListRequest, TurnRecord, article_key
from nlp.intent_classifier import predict_intent
from nlp.keyword_stats import conversation_words
from nlp import lexicon
from nlp.recommender import (
    recommend_for_article,
    recommend_for_profile,
    record_interaction,
)
from nlp.turn_parser import ParsedTurn, describe as describe_turn, parse_turn
from processing.chunking import split_text
from processing.sentences import split_sentences
from processing.text_matching import accented_lower, matched_keywords


# Nạp pipeline nặng theo nhu cầu, tránh import PyTorch ngay khi mở ứng dụng.
def ask(*args, **kwargs):
    from rag.pipeline import ask as pipeline_ask

    return pipeline_ask(*args, **kwargs)


def retrieve(*args, **kwargs):
    from rag.pipeline import retrieve as pipeline_retrieve

    return pipeline_retrieve(*args, **kwargs)


def group_chunks_by_article(*args, **kwargs):
    from rag.pipeline import group_chunks_by_article as pipeline_group

    return pipeline_group(*args, **kwargs)


def generate_answer(*args, **kwargs):
    from rag.pipeline import generate_answer as pipeline_generate_answer

    return pipeline_generate_answer(*args, **kwargs)


def _order_by_date(articles):
    from rag.pipeline import order_by_date

    return order_by_date(articles)


def stream_answer(*args, **kwargs):
    from rag.pipeline import stream_answer as pipeline_stream_answer

    return pipeline_stream_answer(*args, **kwargs)


def _extract_query_keywords(text: str) -> list[str]:
    try:
        from rag.pipeline import get_keyword_list

        return get_keyword_list(text)
    except Exception:
        return _extract_content_tokens(text)


def _normalize_label(value: str) -> str:
    """Chuẩn hóa chữ hoa/thường, dấu tiếng Việt và dấu phân cách."""
    value = str(value or "").casefold().replace("đ", "d")
    value = unicodedata.normalize("NFD", value)
    value = "".join(char for char in value if unicodedata.category(char) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


INTRODUCTION_RESPONSE = f"""Tôi là Trợ lý đọc báo thông minh, hỗ trợ bạn khai thác thông tin từ các bài báo tiếng Việt.

Các chức năng chính:
- Tìm bài báo theo chuyên mục và nguồn báo ({", ".join(SOURCE_DISPLAY.values())}).
- Tìm kiếm bài báo theo từ khóa chính xác và ngữ nghĩa.
- Cập nhật bài báo mới nhất theo chủ đề hoặc chuyên mục.
- Tóm tắt nhanh nội dung bài báo.
- Hỏi đáp trực tiếp dựa trên nội dung bài báo, hỗ trợ hỏi nối tiếp theo ngữ cảnh.
- Phân loại chủ đề bài báo và gợi ý bài viết liên quan.
"""


TOPIC_QUERY_ALIASES = {
    "Thời sự": ("thời sự", "news"),
    "Kinh tế": ("kinh tế", "economy", "economic"),
    "Công nghệ": ("công nghệ", "tech", "technology", "khoa học công nghệ", "khoa học và công nghệ"),
    "Giải trí": ("giải trí", "entertainment", "điện ảnh", "âm nhạc", "showbiz"),
    "Thể thao": ("thể thao", "sports"),
}

CATEGORY_VALUE_ALIASES = {
    "Thời sự": ("news", "category news", "thoi su"),
    "Kinh tế": ("economy", "category economy", "kinh te"),
    "Công nghệ": ("tech", "technology", "category tech", "cong nghe", "khoa hoc cong nghe"),
    "Giải trí": ("entertainment", "category entertainment", "giai tri"),
    "Thể thao": ("sports", "category sports", "the thao"),
}

_EXTRA_SOURCE_ALIASES: dict[str, tuple[str, ...]] = {
    "vnexpress": ("vn express",),
    "tuoitre": ("tuổi trẻ online", "tuoi tre online"),
    "tienphong": ("báo tiền phong", "bao tien phong"),
}

SOURCE_ALIASES: dict[str, tuple[str, ...]] = {
    slug: tuple(
        dict.fromkeys(
            norm
            for part in (slug, label, *_EXTRA_SOURCE_ALIASES.get(slug, ()))
            for norm in (_normalize_label(part),)
            if norm
        )
    )
    for slug, label in SOURCE_DISPLAY.items()
}

_PUBLISHER_STOP_TOKENS = {
    tok
    for aliases in SOURCE_ALIASES.values()
    for alias in aliases
    for tok in alias.split()
}

_SOURCE_MENTION_VARIANTS = sorted(
    {
        raw.strip()
        for slug, label in SOURCE_DISPLAY.items()
        for raw in (
            slug,
            label,
            label.casefold(),
            _normalize_label(label),
            *_EXTRA_SOURCE_ALIASES.get(slug, ()),
        )
        if raw and raw.strip()
    },
    key=len,
    reverse=True,
)
_SOURCE_MENTION_REGEX = re.compile(
    r"\b(?:trên|từ|của)?\s*(?:báo\s+)?(?:"
    + "|".join(
        r"vn\s*express" if item.casefold() == "vn express" else r"\s+".join(re.escape(part) for part in item.split())
        for item in _SOURCE_MENTION_VARIANTS
    )
    + r")\b",
    flags=re.IGNORECASE,
)

LATEST_CUES = (
    "moi nhat",
    "gan day",
    "moi day",
    "hom nay",
    "vua dang",
    "vua cap nhat",
    "moi cap nhat",
    "cap nhat moi nhat",
    "cap nhat gan day",
    "tin moi",
    "bai moi",
)

LATEST_QUERY_STOPWORDS = {
    "tim", "kiem", "tra", "cuu", "hay", "giup", "cho", "toi",
    "minh", "ban", "xin", "vui", "long", "xem", "hien",
    "liet", "ke", "dua", "bai", "bao", "viet", "tin",
    "tuc", "ve", "lien", "quan", "den", "moi", "nhat", "gan",
    "day", "hom", "nay", "vua", "dang", "cap", "nhat", "cac",
    "nhung", "mot", "so", "tat", "ca", "trong", "theo", "noi",
    "dung", "chu", "de", "nhac", "toi", "de", "cap", "tren",
    "cua", "tu",
    "article", "articles", "news", "latest", "newest", "recent",
    "recently", "today", "about", "find", "one", "mentioning",
    "search", "show", "me", "the", "for", "of",
} | _PUBLISHER_STOP_TOKENS

_CARD_TIP = (
    '*Gợi ý: Nhấn **Tóm tắt**, **Đọc bài**, **Hỏi bài này** trên thẻ bên dưới, '
    'hoặc gõ **"Tóm tắt bài số 1"**.*'
)


def _extract_source(question: str) -> str | None:
    """Nhận diện nguồn báo được nhắc trong câu hỏi."""
    normalized = f" {_normalize_label(question)} "
    matched = []
    for source_slug, aliases in SOURCE_ALIASES.items():
        if any(f" {alias} " in normalized for alias in aliases):
            matched.append(source_slug)
    return matched[0] if len(matched) == 1 else None


def _strip_source_mentions(question: str) -> str:
    """Loại bỏ tên báo khỏi chuỗi truy vấn sau khi đã trích xuất bộ lọc source."""
    cleaned = _SOURCE_MENTION_REGEX.sub(" ", question or "")
    return " ".join(cleaned.split())


def _extract_topic(question: str) -> str | None:
    """Nhận diện một trong 5 chuyên mục chính được hỗ trợ trong câu người dùng."""
    normalized_question = f" {_normalize_label(question)} "
    matched_topics = set()

    for topic, aliases in TOPIC_QUERY_ALIASES.items():
        for alias in aliases:
            normalized_alias = _normalize_label(alias)
            if normalized_alias and f" {normalized_alias} " in normalized_question:
                matched_topics.add(topic)

    if len(matched_topics) != 1:
        return None

    return next(iter(matched_topics))


def _has_topic_search_cue(question: str) -> bool:
    """Nhận biết cách diễn đạt yêu cầu lọc theo chuyên mục."""
    normalized_question = f" {_normalize_label(question)} "
    cues = (
        "chuyen muc",
        "danh muc",
        "theo linh vuc",
        "thuoc linh vuc",
        "theo chu de",
        "thuoc chu de",
        "theo chuyen muc",
        "theo danh muc",
        "trong muc",
        "thuoc muc",
        "o muc",
    )
    return any(f" {cue} " in normalized_question for cue in cues)


def _has_search_cue(question: str) -> bool:
    """Nhận biết yêu cầu tìm kiếm bài báo theo thực thể hoặc từ khóa."""
    normalized_question = f" {_normalize_label(question)} "
    cues = (
        "tim bai",
        "tim mot bai",
        "tim cac bai",
        "tim tin",
        "tim kiem",
        "tra cuu",
        "nhac den",
        "nhac toi",
        "de cap",
        "co bai nao",
        "co bai viet nao",
        "co tin nao",
        "co noi dung nao",
        "bai nao noi ve",
        "bai nao nhac",
        "find one",
        "mentioning",
        "find articles",
        "search for",
    )
    return any(f" {cue} " in normalized_question for cue in cues) or bool(
        _SEARCH_WITH_FILLER.search(normalized_question)
    )


# "tìm cho tôi bài", "tìm giúp mình vài tin", "kiếm cho tôi các bài báo" (folded text).
_SEARCH_WITH_FILLER = re.compile(
    r" (?:tim|kiem)(?: (?:giup|cho|ho|dum|gium))?(?: (?:toi|minh|em|tui))?"
    r"(?: (?:mot|vai|cac|nhung|them|mot vai|mot so))? (?:bai|tin)\b"
)

# A topic named after "liên quan đến", "về", "nói về"... that is not an article
# reference ("liên quan đến bài này", "về bài số 2").
_NAMED_TOPIC = re.compile(
    r" (?:lien quan (?:den|toi)|noi ve|viet ve|xoay quanh|ve chu de|ve) "
    r"(?!(?:bai|tin|ket qua|noi dung|chu de|so thich|lich su|toi|minh)\b)\w"
)


def _names_topic(question: str) -> bool:
    """"... liên quan đến Messi", "gợi ý bài về giá vàng": the message names its own topic."""
    return bool(_NAMED_TOPIC.search(f" {_normalize_label(question)} "))


# The same markers on the original text, typed with or without accents.
_TOPIC_MARKER = re.compile(
    r"\b(?:(?:liên|lien) (?:quan|quan) (?:đến|tới|den|toi)|(?:nói|noi|viết|viet) (?:về|ve)"
    r"|xoay quanh|(?:về|ve) (?:chủ|chu) (?:đề|de)|về|ve)\s+",
)


def _named_topic_text(question: str) -> str:
    """The words after the first topic marker: "Đề xuất bài về giá vàng" -> "giá vàng"."""
    match = _TOPIC_MARKER.search((question or "").casefold())
    return question[match.end():].strip(" ?.!") if match else ""


#: Folded question phrases that ask for a fact from the news rather than a list of articles.
QUESTION_CUES = (
    "vi sao", "tai sao", "the nao", "ra sao", "bao nhieu", "khi nao", "bao gio",
    "o dau", "la gi", "la ai", "ai la", "nguyen nhan", "co phai",
)


def _has_question_cue(question: str) -> bool:
    """Nhận biết câu hỏi cần trả lời (vì sao, bao nhiêu, ai…, hoặc kết thúc bằng '?')."""
    normalized_question = f" {_normalize_label(question)} "
    if (question or "").strip().endswith("?") or normalized_question.startswith(" ai "):
        return True
    return any(f" {cue} " in normalized_question for cue in QUESTION_CUES)


def _has_latest_cue(question: str) -> bool:
    """Nhận biết yêu cầu ưu tiên bài báo mới nhất/gần đây."""
    normalized_question = f" {_normalize_label(question)} "
    return any(f" {cue} " in normalized_question for cue in LATEST_CUES)


def _wants_classification(question: str, intent: str) -> bool:
    """Detect user request to classify an article or text snippet into a news category."""
    normalized = f" {_normalize_label(question)} "
    explicit_cues = (
        " phan loai ",
        " xep loai ",
        " thuoc chuyen muc nao ",
        " thuoc chuyen muc gi ",
        " thuoc linh vuc nao ",
        " thuoc linh vuc gi ",
        " thuoc chu de nao ",
        " thuoc chu de gi ",
        " xac dinh chu de ",
        " xac dinh chuyen muc ",
        " nhan dien chu de ",
        " chuyen muc cua bai ",
        " chu de cua bai ",
    )
    if any(cue in normalized for cue in explicit_cues):
        return True
    if intent == "text_classification":
        if _has_topic_search_cue(question) and _extract_topic(question) is not None:
            return False
        return True
    return False


def _extract_classification_inline_text(question: str) -> str:
    """Extract inline text to classify after ':' or an explicit classification prefix."""
    raw = (question or "").strip()
    if ":" in raw:
        prefix, body = raw.split(":", 1)
        body = body.strip()
        prefix_norm = f" {_normalize_label(prefix)} "
        if any(
            cue in prefix_norm
            for cue in (" phan loai ", " xep loai ", " chuyen muc ", " chu de ", " linh vuc ")
        ) and len(body.split()) >= 3:
            return body

    match = re.match(
        r"^\s*(?:hãy\s+)?(?:phân\s+loại|xếp\s+loại|xác\s+định\s+(?:chủ\s+đề|chuyên\s+mục))"
        r"(?:\s+(?:văn\s+bản|đoạn\s+văn|nội\s+dung|tin|bài(?:\s+viết)?)\s*(?:sau|này)?)?\s*[:\-–]\s*(.+)$",
        raw,
        flags=re.IGNORECASE,
    )
    if match:
        candidate = match.group(1).strip()
        if len(candidate.split()) >= 3:
            return candidate
    return ""


def _wants_recommendation(question: str, intent: str) -> bool:
    """Detect request for similar articles or personalized news recommendations."""
    normalized = f" {_normalize_label(question)} "
    similar_cues = (
        " bai tuong tu ",
        " tin tuong tu ",
        " bai viet tuong tu ",
        " bai bao tuong tu ",
        " tuong tu bai ",
        " giong bai nay ",
        " giong bai do ",
        " bai khac cung chu de ",
        " tin khac cung chu de ",
        " lien quan den bai nay ",
        " lien quan den bai so ",
        " lien quan den bai thu ",
        " lien quan den tin nay ",
    )
    profile_cues = (
        " goi y ",
        " de xuat bai ",
        " de xuat tin ",
        " de xuat cho toi ",
        " de xuat doc ",
        " nen doc gi ",
        " doc gi hom nay ",
        " doc gi tiep ",
        " bai nao hay ",
    )
    if any(cue in normalized for cue in similar_cues + profile_cues):
        return True
    if intent == "recommendation" and not _has_search_cue(question) and not _has_latest_cue(question):
        return True
    return False


def _extract_latest_topic_terms(question: str) -> list[str]:
    """Tách từ khóa nội dung, loại bỏ phần câu lệnh và cụm chỉ thời gian."""
    cleaned_question = re.sub(r"\bhiển\s+thị\b", " ", question or "", flags=re.IGNORECASE)
    cleaned_question = _strip_source_mentions(cleaned_question)
    raw_tokens = re.findall(r"[a-zA-ZÀ-ỹĐđ0-9]+", cleaned_question, flags=re.UNICODE)
    terms = []
    seen = set()

    for token in raw_tokens:
        normalized = _normalize_label(token)
        if not normalized or normalized in LATEST_QUERY_STOPWORDS:
            continue
        if len(normalized) < 2 or normalized in seen:
            continue
        seen.add(normalized)
        terms.append(token.casefold().strip())

    return terms


_FOLLOWUP_STOPWORDS = {
    "tom", "tat", "rut", "gon", "luoc", "y", "chinh", "noi", "dung", "day", "du",
    "chi", "tiet", "toan", "van", "doc", "xem", "nghe", "hien", "thi",
    "bai", "bao", "viet", "tin", "tuc", "nay", "do", "vua", "roi", "moi", "nhat",
    "giup", "toi", "minh", "ban", "cho", "xin", "hay", "vui", "long", "di", "nhe",
    "nha", "voi", "ngan", "lai", "nao", "sao", "the", "la", "gi", "ve", "cua",
    "tu", "tren", "nhung", "cac", "cai", "them", "con", "nua", "khong",
}


def _extract_content_tokens(question: str) -> list[str]:
    """Extract normalized alphanumeric tokens excluding stopwords."""
    tokens = re.findall(r"[a-z0-9]+", _normalize_label(question))
    return [tok for tok in tokens if len(tok) > 1 and tok not in _FOLLOWUP_STOPWORDS]


def _wants_summary_or_detail(question: str, intent: str) -> tuple[bool, bool]:
    """Detect summary or full-detail intent from classifier output and Vietnamese cues."""
    normalized = f" {_normalize_label(question)} "
    wants_summary = intent == "summarization" or any(
        cue in normalized
        for cue in (" tom tat ", " y chinh ", " rut gon ", " tom luoc ", " noi dung chinh ")
    )
    wants_detail = intent == "article_detail" or any(
        cue in normalized
        for cue in (" toan van ", " chi tiet ", " doc bai ", " noi dung day du ", " xem bai ", " xem chi tiet ")
    )
    return wants_summary, wants_detail


def _get_latest_news(limit: int = 10, **filters: Any):
    """Latest articles; ``filters`` are source, category, published_from, published_to."""
    return get_latest_articles(limit=limit, **filters)


def _search_latest_topic_articles(
    terms: list[str],
    limit: int = 10,
    source: str | None = None,
    category: str | None = None,
    **filters: Any,
):
    """``filters``: published_from, published_to, exclude_sources (applied in SQL)."""
    kwargs: dict[str, Any] = {
        "limit": limit,
        "session_factory": SessionLocal,
        "article_model": Article,
        **filters,
    }
    if source is not None:
        kwargs["source"] = source
    if category is not None:
        kwargs["category"] = category
    return search_latest_topic_articles(terms, **kwargs)


def _search_topic_articles(
    category: str,
    limit: int = 10,
    source: str | None = None,
    exclude_sources: list[str] | None = None,
):
    """Articles of one category, given as its database value (e.g. "sports")."""
    kwargs: dict[str, Any] = {
        "accepted_values": {_normalize_label(category)},
        "normalize_fn": _normalize_label,
        "limit": limit,
        "session_factory": SessionLocal,
        "article_model": Article,
    }
    if source is not None:
        kwargs["source"] = source
    if exclude_sources:
        kwargs["exclude_sources"] = list(exclude_sources)
    return search_topic_articles(**kwargs)


def _format_latest_topic_search(
    terms: list[str],
    articles: list[dict[str, Any]],
    total_count: int,
    dated_count: int,
    concise: bool = False,
) -> str:
    """Hiển thị bài theo chủ đề, đã sắp xếp mới nhất trước."""
    topic_text = " ".join(terms)

    if total_count == 0:
        return (
            f"Tôi chưa tìm thấy bài báo chứa các từ khóa **{topic_text}**. "
            "Bạn hãy thử rút gọn hoặc diễn đạt lại chủ đề."
        )

    if dated_count == 0:
        return (
            f"Tôi tìm thấy {total_count} bài báo có nội dung khớp **{topic_text}**, "
            "nhưng các bài này chưa có thông tin ngày đăng nên chưa thể "
            "xác định bài nào mới nhất."
        )

    lines = [
        f"## Bài báo mới nhất về: {topic_text}",
        f"Tìm thấy {total_count} bài phù hợp; hiển thị {len(articles)} bài mới nhất.",
    ]

    if not concise:
        for index, article in enumerate(articles, start=1):
            title = article.get("title") or "Không có tiêu đề"
            newspaper = article.get("source") or "Không rõ nguồn"
            published = (
                article.get("published_at_display")
                or article.get("published_at")
                or "Không rõ ngày đăng"
            )
            url = article.get("url") or ""
            lines.append(f"{index}. **{title}** — {newspaper}")
            lines.append(f"   Ngày đăng: {published}")
            if url.startswith(("https://", "http://")):
                lines.append(f"   {url}")

    missing_date_count = total_count - dated_count
    if missing_date_count > 0:
        lines.append(
            f"\n**Lưu ý:** {missing_date_count} bài khớp từ khóa chưa có ngày đăng, "
            "nên chưa thể sắp xếp theo thời gian mới nhất."
        )
    if dated_count > len(articles) and not concise:
        lines.append(f"\nĐang hiển thị {len(articles)}/{dated_count} bài mới nhất.")
    if concise:
        lines.append(_CARD_TIP)

    return "\n\n".join(lines)


def _format_topic_search(
    topic: str,
    articles: list[dict[str, Any]],
    total_count: int,
    category_found: bool,
    available_categories: list[str],
    concise: bool = False,
) -> str:
    """Trình bày kết quả lọc theo chuyên mục."""
    if not category_found:
        if available_categories:
            available_text = ", ".join(str(value) for value in sorted(set(available_categories)))
            return (
                f"Tôi chưa tìm thấy chuyên mục **{topic}** trong dữ liệu hiện tại. "
                f"Các chuyên mục hiện có: {available_text}."
            )
        return "Hiện chưa có dữ liệu chuyên mục để tìm bài báo theo chủ đề."

    if not articles:
        return f"Hiện chưa có bài báo thuộc chuyên mục **{topic}**."

    lines = [
        f"## Bài báo thuộc chuyên mục: {topic}",
        f"Tìm thấy {total_count} bài báo. Hiển thị {len(articles)} bài:",
    ]

    if not concise:
        for index, article in enumerate(articles, start=1):
            title = article.get("title") or "Không có tiêu đề"
            newspaper = article.get("source") or "Không rõ nguồn"
            published = article.get("published_at_display") or article.get("published_at") or ""
            url = article.get("url") or ""

            lines.append(f"{index}. **{title}** — {newspaper}")
            if published:
                lines.append(f"   Ngày đăng: {published}")
            if url.startswith(("https://", "http://")):
                lines.append(f"   {url}")

    if total_count > len(articles) and not concise:
        lines.append(f"\nĐang hiển thị {len(articles)}/{total_count} bài báo phù hợp.")
    if concise:
        lines.append(_CARD_TIP)

    return "\n\n".join(lines)


@lru_cache(maxsize=1)
def _load_summarizer():
    """Nạp mô hình tóm tắt khi cần."""
    from processing.summarizer import summarize

    return summarize


def _summarize_with_optional_id(body: str, article_id: Any = None) -> str:
    """Invoke cached summarizer while staying compatible with 1-arg test mocks."""
    summarizer_fn = _load_summarizer()
    try:
        return summarizer_fn(body, article_id=article_id)
    except TypeError:
        return summarizer_fn(body)


def _similarity(source: dict[str, Any]) -> float:
    try:
        return float(source.get("similarity") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _rank_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(sources, key=_similarity, reverse=True)


def _search_sources(
    question: str,
    source: str | None = None,
    category: str | None = None,
    exclude_sources: list[str] | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Truy xuất kết hợp từ khóa và ngữ nghĩa, gom thành danh sách bài báo."""
    cleaned_question = _strip_source_mentions(question) if (source or exclude_sources) else question
    safe_limit = max(1, int(limit))
    top_k = max(10, safe_limit * 2)
    candidate_k = max(50, top_k * 4)
    kwargs: dict[str, Any] = {
        "candidate_k": candidate_k,
        "top_k": top_k,
        "max_chunks_per_article": 2,
    }
    if source is not None:
        kwargs["source"] = source
    if category is not None:
        kwargs["category"] = category
    if exclude_sources:
        kwargs["exclude_sources"] = list(exclude_sources)

    chunks = retrieve(cleaned_question or question, **kwargs)
    articles = group_chunks_by_article(chunks)

    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for article in articles:
        item = {
            "article_id": article.get("article_id"),
            "title": article.get("title", ""),
            "sapo": article.get("sapo", ""),
            "source": article.get("source", ""),
            "category": article.get("category", ""),
            "url": article.get("url", ""),
            "published_at": article.get("published_at", ""),
            "published_at_display": article.get("published_at_display", ""),
            "similarity": article.get("similarity", 0.0),
        }
        identity = (
            str(item.get("article_id") or ""),
            str(item.get("url") or ""),
        )
        if identity == ("", ""):
            identity = (str(item.get("title") or ""), "")
        if identity not in seen:
            seen.add(identity)
            sources.append(item)

    return _rank_sources(sources)


def _find_source_with_body(sources: list[dict[str, Any]]):
    """Tìm nguồn có toàn văn (hoặc sapo dự phòng), ưu tiên điểm cao."""
    ranked = _rank_sources(sources)
    sapo_fallback: tuple[dict[str, Any], dict[str, Any]] | None = None
    for source in ranked:
        content = get_article_content(
            article_id=source.get("article_id"),
            url=source.get("url"),
        )
        if content and (content.get("body") or "").strip():
            return source, content
        if sapo_fallback is None and content and (content.get("sapo") or "").strip():
            sapo_fallback = (source, content)
    if sapo_fallback is not None:
        return sapo_fallback
    return None, None


def _format_search_results(sources: list[dict[str, Any]], concise: bool = False) -> str:
    """Tạo danh sách kết quả tìm kiếm, không gọi mô hình sinh câu trả lời."""
    ranked = _rank_sources(sources)
    if not ranked:
        return (
            "Tôi chưa tìm thấy bài báo nào phù hợp trong dữ liệu hiện tại. "
            "Bạn hãy thử diễn đạt lại chủ đề hoặc kiểm tra từ khóa tìm kiếm."
        )

    if concise:
        return f"## Tìm thấy {len(ranked)} bài báo liên quan\n\n{_CARD_TIP}"

    lines = [f"Tôi tìm thấy {len(ranked)} bài báo liên quan:"]
    for i, source in enumerate(ranked, start=1):
        title = source.get("title") or "Không có tiêu đề"
        newspaper = source.get("source") or "Không rõ nguồn"
        url = source.get("url") or ""
        lines.append(f"{i}. **{title}** — {newspaper}")
        if url.startswith(("https://", "http://")):
            lines.append(f"   {url}")
    return "\n\n".join(lines)


def _format_recommendation_results(
    heading: str,
    articles: list[dict[str, Any]],
    *,
    concise: bool = False,
) -> str:
    if not articles:
        return "Hiện chưa có bài viết phù hợp để gợi ý thêm."
    if concise:
        return f"## {heading}\n\n{_CARD_TIP}"
    lines = [f"## {heading}"]
    for i, article in enumerate(articles, start=1):
        title = article.get("title") or "Không có tiêu đề"
        newspaper = article.get("source") or "Không rõ nguồn"
        published = article.get("published_at_display") or article.get("published_at") or ""
        url = article.get("url") or ""
        lines.append(f"{i}. **{title}** — {newspaper}")
        if published:
            lines.append(f"   Ngày đăng: {published}")
        if url.startswith(("https://", "http://")):
            lines.append(f"   {url}")
    return "\n\n".join(lines)


def _empty_retrieval_message(intent: str) -> str:
    if intent == "summarization":
        return (
            "Tôi chưa tìm được bài báo phù hợp để tóm tắt. "
            "Bạn hãy thử nêu rõ tiêu đề hoặc chủ đề của bài báo."
        )
    if intent == "article_detail":
        return (
            "Tôi chưa tìm được toàn văn bài báo phù hợp. "
            "Bạn hãy nêu rõ hơn tiêu đề hoặc chủ đề bài báo."
        )
    return "Tôi chưa tìm thấy bài báo phù hợp. Bạn hãy thử diễn đạt lại yêu cầu."


def _format_latest_news(
    articles: list[dict[str, Any]],
    dated_count: int,
    concise: bool = False,
) -> str:
    """Định dạng danh sách tin mới nhất."""
    if not articles:
        if dated_count == 0:
            return (
                "Hiện chưa có bài báo nào có ngày đăng trong dữ liệu hiện tại. "
                "Tôi chưa thể tạo danh sách tin mới nhất."
            )
        return "Tôi chưa tìm được bài báo có ngày đăng để hiển thị."

    lines = [f"## {len(articles)} bài báo mới nhất"]
    if not concise:
        for i, article in enumerate(articles, start=1):
            title = article.get("title") or "Không có tiêu đề"
            newspaper = article.get("source") or "Không rõ nguồn"
            published = (
                article.get("published_at_display")
                or article.get("published_at")
                or "Không rõ ngày đăng"
            )
            url = article.get("url") or ""
            lines.append(f"{i}. **{title}** — {newspaper}")
            lines.append(f"   Ngày đăng: {published}")
            if url.startswith(("https://", "http://")):
                lines.append(f"   {url}")

    if concise:
        lines.append(_CARD_TIP)
    return "\n\n".join(lines)


def _articles_to_sources(articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build UI-safe source dicts (without chunk text blobs) for retrieved articles."""
    return [
        {
            "source_number": i,
            "article_id": article.get("article_id"),
            "title": article.get("title", ""),
            "sapo": article.get("sapo", ""),
            "source": article.get("source", ""),
            "category": article.get("category", ""),
            "url": article.get("url", ""),
            "published_at": article.get("published_at", ""),
            "published_at_display": article.get("published_at_display", ""),
            "similarity": article.get("similarity"),
        }
        for i, article in enumerate(articles, start=1)
    ]


def _outcome(
    intent: str,
    answer: str,
    sources: list[dict[str, Any]] | None = None,
    *,
    selected_single: bool = False,
    is_list: bool = False,
) -> dict[str, Any]:
    return {
        "kind": "answer",
        "intent": intent,
        "answer": answer,
        "sources": sources or [],
        "selected_single": selected_single,
        "is_list": is_list,
    }


def _with_note(outcome: dict[str, Any], note: str) -> dict[str, Any]:
    """Prefix a short italic note to an answer or a streamed answer."""
    if not note:
        return outcome
    if outcome.get("kind") == "qa_stream":
        inner = outcome["stream"]

        def noted_stream():
            yield note
            yield from inner

        outcome["stream"] = noted_stream()
    else:
        outcome["answer"] = note + str(outcome.get("answer") or "")
    return outcome


_QA_CHUNK_SIZE = 220
_QA_CHUNK_OVERLAP = 40


def _select_top_chunks(
    body_text: str,
    question: str,
    *,
    parsed: ParsedTurn | None = None,
    chunk_size: int = _QA_CHUNK_SIZE,
    overlap: int = _QA_CHUNK_OVERLAP,
    top_n: int = 3,
) -> list[str]:
    """Split a long body and keep the top ``top_n`` chunks in article order."""
    words = (body_text or "").split()
    if len(words) <= 350:
        return [body_text] if body_text.strip() else []

    raw_chunks = split_text(body_text, chunk_size=chunk_size, overlap=overlap)
    if len(raw_chunks) <= top_n:
        return raw_chunks

    keywords = _extract_query_keywords(question)
    if not keywords and parsed is not None:
        keywords = list(parsed.topic_words)
    if not keywords:
        return raw_chunks[:top_n]

    exact = parsed.exact_accents if parsed is not None else None
    scored: list[tuple[int, int, int]] = []
    for idx, chunk in enumerate(raw_chunks):
        hits = len(matched_keywords(keywords, chunk, exact=exact))
        scored.append((hits, -idx, idx))

    top_indices = sorted(item[2] for item in sorted(scored, reverse=True)[:top_n])
    return [raw_chunks[idx] for idx in top_indices]


def _article_context(
    target: dict[str, Any],
    content: dict[str, Any] | None,
    *,
    texts: list[str] | None = None,
) -> dict[str, Any] | None:
    """Article in the form the RAG prompt expects, with its publication details."""
    content = content or {}
    body = (content.get("body") or "").strip() or (content.get("sapo") or target.get("sapo") or "").strip()
    if not body and not texts:
        return None
    return {
        "article_id": target.get("article_id") or content.get("article_id"),
        "title": content.get("title") or target.get("title") or "Bài báo",
        "sapo": (content.get("sapo") or target.get("sapo") or "").strip(),
        "source": content.get("source") or target.get("source", ""),
        "category": content.get("category") or target.get("category", ""),
        "url": content.get("url") or target.get("url", ""),
        "published_at": content.get("published_at") or target.get("published_at", ""),
        "published_at_display": content.get("published_at_display")
        or target.get("published_at_display", ""),
        "texts": list(texts) if texts is not None else [body],
    }


def _limit_sentences(text: str, max_sentences: int | None) -> str:
    if not max_sentences:
        return text
    sentences = split_sentences(text)
    return " ".join(sentences[:max_sentences]) if sentences else text


def _format_summary(summary: str | None, body: str, max_sentences: int | None) -> str:
    """Clean a generated summary, falling back to opening sentences if empty."""
    text = (summary or "").strip()
    if not text and body.strip():
        from processing.summarizers.extractive import LeadSummarizer

        text = LeadSummarizer(num_sentences=max_sentences or 2).summarize(body)
    return _limit_sentences(text.strip(), max_sentences) if text else ""


def _article_text(article: dict[str, Any], content: dict[str, Any] | None) -> str:
    return " ".join(
        str(value or "")
        for value in (
            article.get("title"), article.get("source"), article.get("sapo"),
            (content or {}).get("title"), (content or {}).get("source"),
            (content or {}).get("sapo"), (content or {}).get("body"),
        )
    )


def _manner_words(parsed: ParsedTurn) -> set[str]:
    """Adjectives that modify a verb or the question ("biết chính xác"), not a noun."""
    manner: set[str] = set()
    for index, (word, tag) in enumerate(zip(parsed.words, parsed.tags)):
        if tag.startswith("A") and (index == 0 or not parsed.tags[index - 1].startswith("N")):
            manner.add(accented_lower(word))
    return manner


def _stays_on_article(
    parsed: ParsedTurn,
    article: dict[str, Any],
    content: dict[str, Any] | None = None,
) -> bool:
    """Is a question asked while an article is open still about that article?

    If the question introduces new proper names (``parsed.entity_words``) not present
    in the article, return False so the assistant leaves the open/pinned article
    and searches the corpus instead of answering from the wrong article.
    """
    text = _article_text(article, content)
    exact = parsed.exact_accents

    for entity in parsed.entity_words:
        if not matched_keywords([entity], text, exact=exact):
            return False

    if parsed.relative == "current" or parsed.refers_back:
        return True

    missing = [word for word in parsed.topic_words if not matched_keywords([word], text, exact=exact)]
    if not missing:
        return True

    manner = _manner_words(parsed)
    for word in missing:
        if word in parsed.predicate_words:
            continue
        if word in parsed.frame_words or lexicon.is_one_of(word, lexicon.QUESTION_NOUNS, exact):
            continue
        if word in manner:
            continue
        return False
    return True


_CURRENCY_EVIDENCE_RE = re.compile(
    r"(?:\d[\d.,]*\s*(?:tỷ|triệu|nghìn|ngàn|đồng|usd|đô|euro)|"
    r"(?:tỷ|triệu|nghìn|ngàn)\s+đồng)",
    re.IGNORECASE,
)
_NUMERIC_EVIDENCE_RE = re.compile(r"\d|%")


def _quote_matching_sentences(
    question: str,
    body_text: str,
    *,
    parsed: ParsedTurn | None = None,
    limit: int = 2,
) -> str | None:
    """Return matching sentences quoted directly from ``body_text``."""
    sentences = split_sentences(body_text)
    if not sentences:
        return None

    exact = parsed.exact_accents if parsed is not None else None
    raw_keywords = _extract_query_keywords(question)
    if not raw_keywords and parsed is not None:
        raw_keywords = list(parsed.topic_words)
    keywords = [
        word
        for word in raw_keywords
        if not lexicon.is_one_of(word, lexicon.REQUEST_WORDS, exact)
        and not lexicon.is_one_of(word, lexicon.QUOTE_WORDS, exact)
    ]

    normalized = f" {_normalize_label(question)} "
    asks_money = any(
        cue in normalized
        for cue in (
            " so tien ",
            " tien ",
            " kinh phi ",
            " chi phi ",
            " tai tro ",
            " gia tri ",
            " ngan sach ",
            " von ",
            " gia ",
        )
    )
    asks_number = asks_money or any(
        cue in normalized
        for cue in (" so lieu ", " con so ", " ty le ", " phan tram ", " bao nhieu ")
    )

    scored: list[tuple[int, int, str]] = []
    if keywords:
        for idx, sentence in enumerate(sentences):
            hits = len(matched_keywords(keywords, sentence, exact=exact))
            if hits > 0:
                if asks_money and _CURRENCY_EVIDENCE_RE.search(sentence):
                    hits += 2
                elif asks_number and _NUMERIC_EVIDENCE_RE.search(sentence):
                    hits += 1
                scored.append((hits, -idx, sentence))
    elif asks_money:
        for idx, sentence in enumerate(sentences):
            if _CURRENCY_EVIDENCE_RE.search(sentence):
                scored.append((2, -idx, sentence))
        if not scored:
            for idx, sentence in enumerate(sentences):
                if _NUMERIC_EVIDENCE_RE.search(sentence):
                    scored.append((1, -idx, sentence))
    elif asks_number:
        for idx, sentence in enumerate(sentences):
            if _NUMERIC_EVIDENCE_RE.search(sentence):
                scored.append((1, -idx, sentence))

    if not scored:
        return None
    scored.sort(reverse=True)
    chosen = [item[2].strip() for item in scored[:limit]]
    return "\n\n".join(f"> {sentence} [Nguồn 1]" for sentence in chosen)


def _handle_target_article(
    question: str,
    target: dict[str, Any],
    intent: str,
    *,
    action: str | None = None,
    max_sentences: int | None = None,
    preloaded_content: dict[str, Any] | None = None,
    stream_qa: bool = False,
    parsed: ParsedTurn | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Summarize, classify, read, quote, or answer a question about one resolved article."""
    content = preloaded_content or get_article_content(
        article_id=target.get("article_id"),
        url=target.get("url"),
    )
    raw_body = ((content or {}).get("body") or "").strip()
    raw_sapo = ((content or {}).get("sapo") or target.get("sapo") or "").strip()
    body_text = raw_body or raw_sapo

    selected = dict(target)
    selected["title"] = (content or {}).get("title") or target.get("title") or "Bài báo"
    selected.setdefault("sapo", raw_sapo)
    selected.setdefault("source", (content or {}).get("source", ""))
    selected.setdefault("category", (content or {}).get("category", ""))
    selected.setdefault("published_at_display", (content or {}).get("published_at_display", ""))

    if action is None:
        if _wants_classification(question, intent):
            action = "classify"
        elif _asks_for_quote(question):
            action = "quote"
        else:
            wants_summary, wants_detail = _wants_summary_or_detail(question, intent)
            action = "summary" if wants_summary else "detail" if wants_detail else "qa"

    if action == "classify":
        if not (selected["title"] or raw_sapo or raw_body):
            return _outcome(
                "text_classification",
                "Bài báo chưa có đủ nội dung để phân loại chuyên mục.",
                [selected],
                selected_single=True,
            )
        from nlp.text_classifier import predict_category

        result = predict_category(
            title=selected.get("title", ""),
            sapo=raw_sapo,
            body=raw_body,
        )
        cat_slug = str(result.get("category") or "")
        cat_display = str(
            result.get("category_display") or CATEGORY_DISPLAY.get(cat_slug, cat_slug)
        )
        confidence = float(result.get("confidence") or 0.0) * 100
        answer = (
            f"Bài báo **{selected['title']}** thuộc chuyên mục **{cat_display}** "
            f"(độ tin cậy {confidence:.1f}%)."
        )
        return _outcome("text_classification", answer, [selected], selected_single=True)

    sapo_only_note = ""
    if not raw_body and raw_sapo:
        sapo_only_note = "\n\n*(Lưu ý: bài báo chỉ có phần mở đầu)*"

    if not body_text:
        return _outcome(
            intent,
            "Không tìm thấy toàn văn của bài báo được chọn.",
            [target],
            selected_single=True,
        )

    if action == "summary":
        summary = _format_summary(
            _summarize_with_optional_id(body_text, article_id=selected.get("article_id")),
            body_text,
            max_sentences,
        )
        if not summary:
            answer = "Hiện chưa thể tạo bản tóm tắt cho bài báo này."
        else:
            answer = f"## Tóm tắt: {selected['title']}\n\n{summary}{sapo_only_note}"
        return _outcome("summarization", answer, [selected], selected_single=True)

    if action == "quote":
        quoted = _quote_matching_sentences(question, body_text, parsed=parsed)
        if quoted:
            return _outcome("question_answering", quoted, [selected], selected_single=True)

    if action == "detail":
        return _outcome(
            "article_detail",
            f"## {selected['title']}\n\n{body_text}{sapo_only_note}",
            [selected],
            selected_single=True,
        )

    selected_chunks = _select_top_chunks(
        body_text,
        question,
        parsed=parsed,
        top_n=3,
    )
    article_ctx = _article_context(selected, content, texts=selected_chunks) or {
        "article_id": selected.get("article_id"),
        "title": selected["title"],
        "sapo": raw_sapo,
        "source": selected.get("source", ""),
        "category": selected.get("category", ""),
        "url": selected.get("url", ""),
        "published_at": selected.get("published_at", ""),
        "published_at_display": selected.get("published_at_display", ""),
        "texts": selected_chunks,
    }
    if stream_qa:
        return {
            "kind": "qa_stream",
            "intent": "question_answering",
            "stream": stream_answer(question, [article_ctx], chat_history=chat_history),
            "sources": [selected],
            "selected_single": True,
            "is_list": False,
        }

    answer = generate_answer(question, [article_ctx], chat_history=chat_history)
    return _outcome("question_answering", answer, [selected], selected_single=True)


def _bound_contexts(
    contexts: list[dict[str, Any]],
    question: str,
    *,
    parsed: ParsedTurn | None = None,
) -> list[dict[str, Any]]:
    """Ensure every article passed to the LLM has bounded chunk texts."""
    bounded: list[dict[str, Any]] = []
    for ctx in contexts:
        item = dict(ctx)
        existing_texts = [str(t).strip() for t in (item.get("texts") or []) if str(t).strip()]
        if not existing_texts:
            body = (item.get("body") or "").strip() or (item.get("sapo") or "").strip()
            existing_texts = _select_top_chunks(
                body, question, parsed=parsed, top_n=3
            )
        elif len(existing_texts) == 1 and len(existing_texts[0].split()) > 350:
            existing_texts = _select_top_chunks(
                existing_texts[0], question, parsed=parsed, top_n=3
            )
        item["texts"] = existing_texts
        bounded.append(item)
    return bounded


def _with_full_text(articles: list[dict[str, Any]], question: str = "", parsed: ParsedTurn | None = None) -> list[dict[str, Any]]:
    """Hydrate retrieved articles while preserving retrieved chunk texts when available."""
    out: list[dict[str, Any]] = []
    for item in articles:
        existing_texts = [str(t).strip() for t in (item.get("texts") or []) if str(t).strip()]
        if existing_texts:
            out.append(dict(item))
            continue
        content = get_article_content(article_id=item.get("article_id"), url=item.get("url"))
        if content is None:
            out.append(dict(item))
            continue
        body = (content.get("body") or "").strip() or (content.get("sapo") or item.get("sapo") or "").strip()
        texts = _select_top_chunks(body, question, parsed=parsed, top_n=2)
        context = _article_context(item, content, texts=texts)
        if context is None:
            out.append(dict(item))
            continue
        context["similarity"] = item.get("similarity", 0.0)
        out.append(context)
    return out


def _answer_from_articles(
    question: str,
    contexts: list[dict[str, Any]],
    *,
    stream_qa: bool,
    list_positions: list[int] | None = None,
    parsed: ParsedTurn | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Answer a question over one or more resolved/retrieved articles."""
    if not contexts:
        return _outcome(
            "question_answering",
            "Tôi chưa tìm thấy bài báo phù hợp để trả lời câu hỏi này.",
        )

    if not list_positions:
        contexts = _order_by_date(contexts)

    bounded = _bound_contexts(contexts, question, parsed=parsed)
    sources = _articles_to_sources(bounded)
    single = len(sources) == 1 and not list_positions

    if stream_qa:
        outcome: dict[str, Any] = {
            "kind": "qa_stream",
            "intent": "question_answering",
            "stream": stream_answer(
                question,
                bounded,
                chat_history=chat_history,
                list_positions=list_positions,
            ),
            "sources": sources,
            "selected_single": single,
            "is_list": False,
        }
    else:
        answer = generate_answer(
            question,
            bounded,
            chat_history=chat_history,
            list_positions=list_positions,
        )
        outcome = _outcome(
            "question_answering",
            answer,
            sources,
            selected_single=single,
        )

    if list_positions:
        outcome["list_positions"] = list(list_positions)
        if len(list_positions) > 1:
            outcome["compared"] = list(zip(list_positions, bounded))
    return outcome


# --- Resolving which article a message means -------------------------------------


_NO_LIST_MESSAGE = (
    "Hiện chưa có danh sách bài báo nào trong cuộc trò chuyện. "
    "Bạn hãy tìm kiếm chủ đề hoặc xem tin mới nhất trước khi chọn số thứ tự bài."
)


def _resolve_targets(
    parsed: ParsedTurn,
    state: ConversationState,
) -> tuple[list[dict[str, Any]], str, str | None]:
    """Articles the message points to: (targets, note for the reply, error message)."""
    items = state.items
    if parsed.item_refs:
        if not items:
            return [], "", _NO_LIST_MESSAGE
        out_of_range = [ref for ref in parsed.item_refs if not 1 <= ref <= len(items)]
        if out_of_range:
            return [], "", (
                f"Danh sách vừa rồi chỉ có {len(items)} bài báo "
                f"(từ số 1 đến số {len(items)}). Bạn hãy chọn số thứ tự trong khoảng này."
            )
        note = ""
        if state.empty_request is not None:
            older = state.list_request.describe() if state.list_request else "danh sách trước"
            note = (
                f"*(Lần tìm gần nhất \"{state.empty_request.describe()}\" không có kết quả; "
                f"số thứ tự theo danh sách trước: {older}.)*\n\n"
            )
        return [items[ref - 1] for ref in parsed.item_refs], note, None

    if parsed.relative is None:
        return [], "", None

    current = state.current_article()
    if parsed.relative == "remaining":
        return _remaining_article(state)

    if parsed.relative == "current":
        if current is not None:
            return [current], "", None
        last_was_answer = state.last is not None and state.last.intent == "question_answering"
        if last_was_answer and state.last.sources:
            cited = _cited_articles(state)
            if len(cited) == 1:
                return cited, "", None
            if len(cited) > 1 and not parsed.is_question:
                choices = "; ".join(f"{i}. {a.get('title', '')}" for i, a in enumerate(cited, start=1))
                return [], "", f"Câu trả lời vừa rồi dẫn từ {len(cited)} bài: {choices}. Bạn muốn nói bài nào?"
        if items and not last_was_answer:
            return [items[0]], "", None
        return [], "", None

    if not items:
        return [], "", _NO_LIST_MESSAGE
    if parsed.relative == "first":
        return [items[0]], "", None
    if parsed.relative == "last":
        return [items[-1]], "", None
    position = state.index_of(current)
    if position is None:
        if parsed.relative == "next":
            return [items[0]], "", None
        return [], "", "Bạn chưa mở bài nào trong danh sách nên chưa có bài trước đó."
    step = 1 if parsed.relative == "next" else -1
    new_position = position + step
    if not 0 <= new_position < len(items):
        edge = "cuối" if step > 0 else "đầu"
        return [], "", f"Đây đã là bài {edge} của danh sách ({position + 1}/{len(items)})."
    return [items[new_position]], "", None


def _remaining_article(state: ConversationState) -> tuple[list[dict[str, Any]], str, str | None]:
    """"Bài còn lại": of the articles last compared, the one the previous answer did not name."""
    last = state.last
    compared = list(last.compared) if last else []
    if len(compared) >= 2:
        named = {article_key(source) for source in last.sources}
        rest = [article for _, article in compared if article_key(article) not in named]
        if len(rest) == 1:
            return rest, "", None
        choices = " hay ".join(f"bài {position} (\"{article.get('title', '')}\")" for position, article in compared)
        return [], "", f"Bạn muốn nói bài nào: {choices}?"
    return [], "", "Chưa có hai bài nào vừa được so sánh nên chưa rõ \"bài còn lại\" là bài nào."


def _cited_articles(state: ConversationState) -> list[dict[str, Any]]:
    """Articles referenced by the previous answer, in order."""
    last = state.last
    if last is None:
        return []
    return list(last.sources)


def _targets_cover_topic(targets: list[dict[str, Any]], parsed: ParsedTurn) -> bool:
    """A number like "lần thứ 8" only points to an item when that item is about the question."""
    if not parsed.entity_words:
        return True
    for target in targets:
        content = get_article_content(article_id=target.get("article_id"), url=target.get("url")) or {}
        text = " ".join(
            str(value or "")
            for value in (target.get("title"), target.get("sapo"), content.get("title"), content.get("body"))
        )
        if matched_keywords(parsed.entity_words, text, exact=parsed.exact_accents):
            return True
    return False


def _asks_for_quote(question: str) -> bool:
    """"Hãy trích câu nêu số tiền": the article's own sentence is wanted."""
    lowered = f" {accented_lower(question)} "
    return any(f" {word} " in lowered for word in lexicon.QUOTE_WORDS)


def _target_action(question: str, parsed: ParsedTurn, intent: str) -> str:
    if _wants_classification(question, intent):
        return "classify"
    if _asks_for_quote(question):
        return "quote"
    wants_summary, wants_detail = _wants_summary_or_detail(question, "")
    if wants_summary:
        return "summary"
    if wants_detail:
        return "detail"
    if parsed.max_sentences:
        return "summary"
    if parsed.is_question:
        return "qa"
    if intent == "summarization":
        return "summary"
    return "detail"


# --- Lists -------------------------------------------------------------------------


def _date_note(request: ListRequest) -> tuple[ListRequest, str]:
    """Drop a date filter that lies outside the archive, with a note saying so."""
    if request.date_from is None:
        return request, ""
    oldest, newest = get_archive_date_range()
    if newest is not None and request.date_from > newest:
        note = (
            f"*(Dữ liệu chỉ có bài đến ngày {newest:%d/%m/%Y}, chưa có bài ngày "
            f"{request.date_from:%d/%m/%Y}. Dưới đây là các bài mới nhất hiện có.)*\n\n"
        )
        return replace(request, date_from=None, date_to=None), note
    if oldest is not None and request.date_to is not None and request.date_to < oldest:
        note = f"*(Dữ liệu bắt đầu từ ngày {oldest:%d/%m/%Y}.)*\n\n"
        return replace(request, date_from=None, date_to=None), note
    return request, ""


def _run_list_request(request: ListRequest, *, concise_list: bool) -> dict[str, Any]:
    """Produce a list of articles for a latest / topic / category / keyword request."""
    request, note = _date_note(request)
    limit = request.count or 10
    skip = set(request.skip)
    fetch = limit + len(skip)
    words = request.topic_words
    excluded = [value for value in request.exclude_sources if value != request.source]

    def unseen(articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [a for a in articles if article_key(a) not in skip][:limit]

    def filters(*keys: str) -> dict[str, Any]:
        values = {
            "source": request.source,
            "category": request.category,
            "published_from": request.date_from,
            "published_to": request.date_to,
            "exclude_sources": excluded or None,
        }
        return {key: values[key] for key in keys if values[key] is not None}

    dated_category = request.action == "category" and request.date_from is not None and not words
    if (
        request.action == "latest"
        or dated_category
        or (request.action in {"latest_topic", "search"} and not words)
    ):
        articles, _total_count, dated_count = _get_latest_news(
            limit=fetch,
            **filters("source", "category", "published_from", "published_to", "exclude_sources"),
        )
        articles = unseen(articles)
        answer = _format_latest_news(articles, dated_count, concise=concise_list)
        return _with_note(_outcome("latest_news", answer, articles, is_list=True), note)

    if request.action == "latest_topic" or (request.action == "search" and request.date_from is not None):
        articles, total_count, dated_count = _search_latest_topic_articles(
            words,
            limit=fetch,
            **filters("source", "category", "published_from", "published_to", "exclude_sources"),
        )
        articles = unseen(articles)
        answer = _format_latest_topic_search(words, articles, total_count, dated_count, concise=concise_list)
        return _with_note(_outcome("latest_topic_search", answer, articles, is_list=True), note)

    if request.action == "category" and not words and request.category:
        articles, total_count, category_found, available = _search_topic_articles(
            request.category, limit=fetch, **filters("source", "exclude_sources")
        )
        articles = unseen(articles)
        label = CATEGORY_DISPLAY.get(request.category, request.category)
        answer = _format_topic_search(label, articles, total_count, category_found, available, concise=concise_list)
        return _with_note(_outcome("topic_search", answer, articles, is_list=True), note)

    query = request.question or " ".join(words)
    search_kwargs = filters("source", "category", "exclude_sources")
    if request.count is not None or request.skip:
        search_kwargs["limit"] = fetch
    sources = unseen(_search_sources(query, **search_kwargs))
    return _with_note(
        _outcome("semantic_search", _format_search_results(sources, concise=concise_list), sources, is_list=True),
        note,
    )


def _compared_articles(state: ConversationState) -> list[tuple[int, dict[str, Any]]]:
    """(list number, article) of the articles the previous turn compared or kept comparing."""
    last = state.last
    if last is None or len(last.compared) < 2:
        return []
    return list(last.compared)


def _within_compared(
    question: str,
    parsed: ParsedTurn,
    compared: list[tuple[int, dict[str, Any]]],
    *,
    stream_qa: bool,
    chat_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """A question about the articles just compared ("bài nào nói về 60.000 nhân viên?")."""
    contexts: list[tuple[int, dict[str, Any]]] = []
    for position, article in compared:
        content = get_article_content(article_id=article.get("article_id"), url=article.get("url"))
        body = ((content or {}).get("body") or "").strip() or ((content or {}).get("sapo") or article.get("sapo") or "").strip()
        chunks = _select_top_chunks(body, question, parsed=parsed, top_n=3)
        context = _article_context(article, content, texts=chunks)
        if context is not None:
            context["_full_text"] = " ".join(
                str(v or "") for v in (context["title"], context["sapo"], body)
            )
            contexts.append((position, context))

    anchors = [
        word for word in dict.fromkeys([*parsed.topic_nouns, *parsed.entity_words])
        if not lexicon.is_one_of(word, lexicon.REQUEST_WORDS)
        and not lexicon.is_one_of(word, lexicon.QUESTION_NOUNS)
    ]
    for word, tag in zip(parsed.words, parsed.tags):
        if tag == "M" or word.isdigit():
            if word not in anchors:
                anchors.append(word)

    asks_which = bool(re.search(r"(?<![\wÀ-ỹ])bài nào(?![\wÀ-ỹ])", accented_lower(question)))
    if asks_which and anchors:
        matching = [
            (position, ctx)
            for position, ctx in contexts
            if len(matched_keywords(anchors, ctx["_full_text"], exact=parsed.exact_accents)) == len(set(anchors))
        ]
        if not matching:
            names = ", ".join(f"bài {position}" for position, _ in contexts)
            clean_sources = [{k: v for k, v in ctx.items() if k != "_full_text"} for _, ctx in contexts]
            outcome = _outcome(
                "question_answering",
                f"Không bài nào trong các bài vừa so sánh ({names}) nhắc tới {' '.join(anchors)}.",
                clean_sources,
            )
            outcome["keeps_list"] = True
            outcome["list_positions"] = [position for position, _ in contexts]
            outcome["compared"] = [(pos, {k: v for k, v in ctx.items() if k != "_full_text"}) for pos, ctx in contexts]
            return outcome

        lead = ", ".join(f"bài {position}" for position, _ in matching)
        snippets: list[str] = []
        for position, ctx in matching:
            quoted = _quote_matching_sentences(question, ctx["_full_text"], parsed=parsed, limit=1)
            if quoted:
                snippets.append(quoted.replace("[Nguồn 1]", f"[Bài {position}]"))
        clean_matching = [{k: v for k, v in ctx.items() if k != "_full_text"} for _, ctx in matching]
        if snippets:
            answer = f"Trong các bài vừa so sánh, {lead} nhắc tới điều này:\n\n" + "\n\n".join(snippets)
            outcome = _outcome("question_answering", answer, _articles_to_sources(clean_matching))
        else:
            outcome = _answer_from_articles(
                question,
                clean_matching,
                stream_qa=stream_qa,
                list_positions=[pos for pos, _ in matching],
                parsed=parsed,
                chat_history=chat_history,
            )
        outcome["list_positions"] = [pos for pos, _ in matching]
        outcome["keeps_list"] = True
        outcome["compared"] = [(pos, {k: v for k, v in ctx.items() if k != "_full_text"}) for pos, ctx in contexts]
        return outcome

    clean_contexts = [{k: v for k, v in ctx.items() if k != "_full_text"} for _, ctx in contexts]
    outcome = _answer_from_articles(
        question,
        clean_contexts,
        stream_qa=stream_qa,
        list_positions=[position for position, _ in contexts],
        parsed=parsed,
        chat_history=chat_history,
    )
    outcome["keeps_list"] = True
    outcome["compared"] = list(zip([position for position, _ in contexts], clean_contexts))
    return outcome


def _narrow_current_list(
    parsed: ParsedTurn,
    state: ConversationState,
    *,
    concise_list: bool,
) -> dict[str, Any]:
    """"Trong những bài này, chỉ lấy bài về X": keep the listed articles about X."""
    kept = []
    for item in state.items:
        content = get_article_content(article_id=item.get("article_id"), url=item.get("url")) or {}
        text = " ".join(str(v or "") for v in (item.get("title"), item.get("sapo"), content.get("body")))
        if matched_keywords(parsed.topic_nouns, text, exact=parsed.exact_accents):
            kept.append(item)
    words = " ".join(parsed.topic_nouns)
    if kept:
        answer = (
            f"## {len(kept)}/{len(state.items)} bài trong danh sách vừa rồi nhắc đến {words}\n\n"
            f"{_CARD_TIP}"
        )
        if not concise_list:
            answer = _format_search_results(kept, concise=False)
        return _outcome("semantic_search", answer, kept, is_list=True)
    base = state.list_request or ListRequest(action="search")
    widened = replace(base, action="search", topic_words=list(parsed.topic_nouns), question=words)
    outcome = _run_list_request(widened, concise_list=concise_list)
    return _with_note(outcome, f"*(Danh sách vừa rồi không có bài nào nhắc đến {words}; mở rộng tìm kiếm thêm.)*\n\n")


# --- Questions ---------------------------------------------------------------------


#: Words that ask about all the compared articles at once ("cả hai", "bài nào").
_ACROSS_ARTICLES = ("cả hai", "cả ba", "mỗi bài", "hai bài", "các bài", "so sánh", "khác nhau", "giống nhau", "bài nào")


def _carried_sources(
    question: str,
    parsed: ParsedTurn,
    state: ConversationState,
) -> list[tuple[int | None, dict[str, Any]]]:
    """Articles of the previous answer that the question is still about, with their list numbers."""
    last = state.last
    if last is None or last.intent != "question_answering" or not last.sources:
        return []
    positions = list(last.positions or [])
    carried: list[tuple[int | None, dict[str, Any]]] = []
    explicit = parsed.relative == "current" or parsed.refers_back
    for index, source in enumerate(last.sources[:5]):
        content = get_article_content(article_id=source.get("article_id"), url=source.get("url"))
        body = ((content or {}).get("body") or "").strip() or ((content or {}).get("sapo") or source.get("sapo") or "").strip()
        chunks = _select_top_chunks(body, question, parsed=parsed, top_n=3)
        context = _article_context(source, content, texts=chunks)
        if context is None:
            continue
        has_new_entity = any(
            not matched_keywords([entity], _article_text(source, content), exact=parsed.exact_accents)
            for entity in parsed.entity_words
        )
        if has_new_entity:
            continue
        if explicit or _stays_on_article(parsed, source, content):
            carried.append((positions[index] if index < len(positions) else None, context))
    return carried


def _follow_up_answer(
    question: str,
    parsed: ParsedTurn,
    state: ConversationState,
    *,
    source: str | None = None,
    category: str | None = None,
    exclude_sources: list[str] | None = None,
    stream_qa: bool,
    chat_history: list[dict[str, str]] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Answer a question that continues the previous answer ("dự án này ở tỉnh nào?")."""
    last = state.last
    previous_words = list(last.topic_words) if last else []
    own_words = list(parsed.topic_words)
    note = f"*(Hiểu là câu hỏi tiếp theo về: {' '.join(previous_words)})*\n\n" if previous_words else ""
    explicit = parsed.relative == "current" or parsed.refers_back

    carried = _carried_sources(question, parsed, state)
    numbered = [(pos, ctx) for pos, ctx in carried if pos is not None]
    asks_across = any(
        re.search(rf"(?<![\wÀ-ỹ]){re.escape(words)}(?![\wÀ-ỹ])", accented_lower(question))
        for words in _ACROSS_ARTICLES
    )
    if len(numbered) > 1 and not parsed.refers_to_list and not asks_across:
        choices = " hay ".join(f"bài {pos} (\"{ctx['title']}\")" for pos, ctx in numbered)
        answer = f"Câu hỏi này có thể nói về {choices}. Bạn muốn hỏi về bài nào?"
        outcome = _outcome("question_answering", answer, [ctx for _, ctx in numbered])
        outcome["keeps_list"] = True
        outcome["list_positions"] = [pos for pos, _ in numbered]
        return outcome, previous_words
    if carried:
        contexts = [ctx for _, ctx in carried]
        positions = [pos for pos, _ in carried] if all(pos is not None for pos, _ in carried) else None
        outcome = _answer_from_articles(
            question,
            contexts,
            stream_qa=stream_qa,
            list_positions=positions,
            parsed=parsed,
            chat_history=chat_history,
        )
        if outcome.get("sources") or explicit:
            return _with_note(outcome, note), previous_words + own_words

    expanded = " ".join(previous_words + own_words) or question
    retrieve_kwargs: dict[str, Any] = {}
    if source is not None:
        retrieve_kwargs["source"] = source
    if category is not None:
        retrieve_kwargs["category"] = category
    if exclude_sources:
        retrieve_kwargs["exclude_sources"] = list(exclude_sources)
    chunks = retrieve(expanded, **retrieve_kwargs)
    if not chunks:
        return _outcome("question_answering", "Tôi chưa tìm thấy bài báo phù hợp để trả lời câu hỏi này."), own_words
    articles = _with_full_text(group_chunks_by_article(chunks), question=question, parsed=parsed)
    outcome = _answer_from_articles(
        question,
        articles,
        stream_qa=stream_qa,
        parsed=parsed,
        chat_history=chat_history,
    )
    return _with_note(outcome, note), previous_words + own_words


def _question_answer(
    question: str,
    parsed: ParsedTurn,
    *,
    source: str | None,
    category: str | None,
    stream_qa: bool,
    exclude_sources: list[str] | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    clean_qa = _strip_source_mentions(question) if (source or exclude_sources) else question
    effective_qa = clean_qa or question
    retrieve_kwargs: dict[str, Any] = {}
    if source is not None:
        retrieve_kwargs["source"] = source
    if category is not None:
        retrieve_kwargs["category"] = category
    if exclude_sources:
        retrieve_kwargs["exclude_sources"] = list(exclude_sources)
    chunks = retrieve(effective_qa, **retrieve_kwargs)
    if not chunks:
        return _outcome("question_answering", "Tôi chưa tìm thấy bài báo phù hợp để trả lời câu hỏi này.")
    articles = _with_full_text(group_chunks_by_article(chunks), question=effective_qa, parsed=parsed)
    return _answer_from_articles(
        effective_qa,
        articles,
        stream_qa=stream_qa,
        parsed=parsed,
        chat_history=chat_history,
    )


# --- The turn ------------------------------------------------------------------------


def _several_targets(
    question: str,
    parsed: ParsedTurn,
    targets: list[dict[str, Any]],
    intent: str,
    *,
    stream_qa: bool,
    chat_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Several articles named by number: summarize or read each, otherwise compare them."""
    wants_summary, wants_detail = _wants_summary_or_detail(question, "")
    if parsed.max_sentences and not wants_detail:
        wants_summary = True
    positions = parsed.item_refs[: len(targets)]
    if wants_summary or wants_detail:
        parts: list[str] = []
        sources: list[dict[str, Any]] = []
        result_intent = "summarization" if wants_summary else "article_detail"
        for position, target in zip(positions, targets):
            part = _handle_target_article(
                question,
                target,
                intent,
                action="summary" if wants_summary else "detail",
                max_sentences=parsed.max_sentences,
                chat_history=chat_history,
            )
            parts.append(f"**Bài {position} trong danh sách**\n\n{part['answer']}")
            sources.extend(part.get("sources") or [target])
        outcome = _outcome(result_intent, "\n\n---\n\n".join(parts), sources)
    else:
        contexts = []
        kept_positions = []
        for position, target in zip(positions, targets):
            content = get_article_content(article_id=target.get("article_id"), url=target.get("url"))
            body = ((content or {}).get("body") or "").strip() or ((content or {}).get("sapo") or target.get("sapo") or "").strip()
            chunks = _select_top_chunks(body, question, parsed=parsed, top_n=2)
            ctx = _article_context(target, content, texts=chunks)
            if ctx is not None:
                contexts.append(ctx)
                kept_positions.append(position)
        outcome = _answer_from_articles(
            question,
            contexts,
            stream_qa=stream_qa,
            list_positions=kept_positions,
            parsed=parsed,
            chat_history=chat_history,
        )
    outcome["keeps_list"] = True
    return outcome


def _is_slots_only(parsed: ParsedTurn) -> bool:
    """A message that only sets filters ("Có tin gì mới ngày 27/10?") asks for a list."""
    return parsed.has_slots and not (
        parsed.topic_nouns or parsed.entity_words or parsed.refers_back or parsed.relative
    )


def _handle_classification(
    question: str,
    parsed: ParsedTurn,
    state: ConversationState,
    *,
    source: str | None,
    category: str | None,
    exclude_sources: list[str] | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    inline_text = _extract_classification_inline_text(question)
    if inline_text:
        from nlp.text_classifier import predict_category

        result = predict_category(body=inline_text)
        cat_slug = str(result.get("category") or "")
        cat_display = str(
            result.get("category_display") or CATEGORY_DISPLAY.get(cat_slug, cat_slug)
        )
        confidence = float(result.get("confidence") or 0.0) * 100
        return _outcome(
            "text_classification",
            f"Nội dung bạn cung cấp thuộc chuyên mục **{cat_display}** (độ tin cậy {confidence:.1f}%).",
        )

    targets, note, error = _resolve_targets(parsed, state)
    if error:
        return _outcome("text_classification", error)

    target = targets[0] if targets else (
        state.current_article() or (state.items[0] if state.items and not parsed.topic_words else None)
    )
    if target is not None:
        outcome = _handle_target_article(
            question,
            target,
            "text_classification",
            action="classify",
            parsed=parsed,
            chat_history=chat_history,
        )
        return _with_note(outcome, note)

    if parsed.topic_words:
        cls_kwargs: dict[str, Any] = {"source": source, "category": category}
        if exclude_sources:
            cls_kwargs["exclude_sources"] = list(exclude_sources)
        sources = _search_sources(question, **cls_kwargs)
        if sources:
            source_item, content = _find_source_with_body(sources)
            chosen = source_item or sources[0]
            return _handle_target_article(
                question,
                chosen,
                "text_classification",
                action="classify",
                preloaded_content=content,
                parsed=parsed,
                chat_history=chat_history,
            )

    return _outcome(
        "text_classification",
        "Bạn muốn phân loại bài báo nào? Hãy chọn một bài báo hoặc nhập nội dung sau dấu hai chấm "
        "(ví dụ: \"Phân loại văn bản: ...\").",
    )


def _handle_recommendation(
    question: str,
    parsed: ParsedTurn,
    state: ConversationState,
    *,
    source: str | None = None,
    category: str | None = None,
    exclude_sources: list[str] | None = None,
    concise_list: bool,
    user_profile: Any | None = None,
) -> dict[str, Any]:
    exclude_ids = (
        {str(x).strip() for x in getattr(user_profile, "viewed_article_ids", []) if str(x).strip()}
        if user_profile is not None
        else None
    )

    targets, note, error = _resolve_targets(parsed, state)
    if error:
        return _outcome("recommendation", error)

    rec_limit = max(1, int(parsed.count)) if parsed.count else 4
    filter_kwargs: dict[str, Any] = {}
    if source is not None:
        filter_kwargs["source"] = source
    if category is not None:
        filter_kwargs["category"] = category
    if exclude_sources:
        filter_kwargs["exclude_sources"] = tuple(exclude_sources)

    normalized = f" {_normalize_label(question)} "
    asks_similar = any(
        cue in normalized
        for cue in (" tuong tu ", " giong bai ", " cung chu de ", " lien quan den bai ")
    )
    target = targets[0] if targets else (
        (state.current_article() or (state.items[0] if state.items else None))
        if asks_similar
        else None
    )

    if target is not None:
        hydrated = target
        if not target.get("sapo") or not target.get("category"):
            content = get_article_content(article_id=target.get("article_id"), url=target.get("url"))
            if content:
                hydrated = {**target, **content}
        recs = recommend_for_article(
            hydrated,
            limit=rec_limit,
            exclude_ids=exclude_ids,
            **filter_kwargs,
        )
        if recs:
            title = hydrated.get("title") or "bài báo đã chọn"
            answer = _format_recommendation_results(
                f"Bài viết tương tự: {title}",
                recs,
                concise=concise_list,
            )
            return _with_note(_outcome("recommendation", answer, recs, is_list=True), note)

    recs, caption = recommend_for_profile(user_profile, limit=rec_limit, **filter_kwargs)
    answer = _format_recommendation_results(caption, recs, concise=concise_list)
    return _with_note(_outcome("recommendation", answer, recs, is_list=True), note)


def _decide(
    question: str,
    parsed: ParsedTurn,
    state: ConversationState,
    *,
    source_filter: str | None,
    category_filter: str | None,
    concise_list: bool,
    stream_qa: bool,
    chat_history: list[dict[str, str]] | None = None,
    user_profile: Any | None = None,
) -> tuple[dict[str, Any], TurnRecord]:
    source = None if parsed.all_sources else (parsed.source or source_filter)
    exclude_sources = [value for value in parsed.exclude_sources if value != source]
    category = parsed.category or category_filter
    record = TurnRecord(
        question=question,
        intent="",
        topic_words=list(parsed.topic_words),
        max_sentences=parsed.max_sentences,
    )
    intent = predict_intent(question)

    # Small talk: trusted only when the message has no topic of its own.
    small_talk_words = conversation_words()
    if (
        intent in {"greeting", "introduction"}
        and all(word in small_talk_words for word in parsed.topic_words)
        and not (parsed.item_refs or parsed.relative)
        and not _wants_classification(question, intent)
        and not _wants_recommendation(question, intent)
    ):
        record.topic_words = []
        if intent == "greeting":
            answer = (
                "Xin chào! Tôi là Trợ lý đọc báo thông minh. "
                "Tôi có thể giúp bạn tìm kiếm, tóm tắt, phân loại, gợi ý và hỏi đáp "
                "về các bài báo tiếng Việt."
            )
        else:
            answer = INTRODUCTION_RESPONSE
        return _outcome(intent, answer), record

    # 0. Classification or recommendation requests.
    if _wants_classification(question, intent):
        return _handle_classification(
            question,
            parsed,
            state,
            source=source,
            category=category,
            exclude_sources=exclude_sources,
            chat_history=chat_history,
        ), record

    # "Gợi ý bài liên quan đến Messi" asks for articles on Messi, not for today's
    # highlights or articles similar to the open one: it is handled as a search
    # below, on the words after "về / liên quan đến" only, so the request verb
    # ("đề xuất" is also a common news word) is not searched for.
    search_question = question
    if _wants_recommendation(question, intent) and _names_topic(question) and not parsed.item_refs:
        topic_text = _named_topic_text(question)
        folded_topic = f" {_normalize_label(topic_text)} "
        named_words = [w for w in parsed.topic_words if f" {_normalize_label(w)} " in folded_topic]
        if named_words:
            parsed = replace(
                parsed,
                topic_words=named_words,
                topic_nouns=[w for w in parsed.topic_nouns if w in named_words],
            )
            record.topic_words = list(named_words)
            search_question = topic_text
    if _wants_recommendation(question, intent) and search_question == question:
        return _handle_recommendation(
            question,
            parsed,
            state,
            source=source,
            category=category,
            exclude_sources=exclude_sources,
            concise_list=concise_list,
            user_profile=user_profile,
        ), record

    # 1. A specific article: number, position or "bài này".
    targets, note, error = _resolve_targets(parsed, state)
    if error:
        return _outcome(intent, error), record
    if targets and parsed.item_refs and not parsed.refs_named and not _targets_cover_topic(targets, parsed):
        targets, note = [], ""
    if not targets and _asks_for_quote(question):
        cited = _cited_articles(state) if state.last and state.last.intent == "question_answering" else []
        fallback = state.current_article() or (cited[0] if len(cited) == 1 else None)
        if fallback is not None:
            targets = [fallback]
    if targets:
        if len(targets) > 1:
            outcome = _several_targets(
                question,
                parsed,
                targets,
                intent,
                stream_qa=stream_qa,
                chat_history=chat_history,
            )
            return _with_note(outcome, note), record
        action = _target_action(question, parsed, intent)
        outcome = _handle_target_article(
            question,
            targets[0],
            intent,
            action=action,
            max_sentences=parsed.max_sentences,
            stream_qa=stream_qa,
            parsed=parsed,
            chat_history=chat_history,
        )
        return _with_note(outcome, note), record
    if parsed.relative == "current" and not parsed.is_question and state.current_article() is None and not state.items:
        return _outcome(
            intent,
            "Hiện chưa có bài báo nào đang được chọn. Bạn hãy tìm kiếm hoặc chọn một bài báo trước nhé.",
        ), record
    wants_summary, wants_detail = _wants_summary_or_detail(question, intent)
    changes_list = bool(
        parsed.source or parsed.category or parsed.date_from or parsed.exclude_sources
        or parsed.all_sources or parsed.refers_back or parsed.wants_other
    )
    if (wants_summary or wants_detail) and not parsed.topic_nouns and not parsed.is_question and not changes_list:
        target = state.current_article() or (state.items[0] if state.items else None)
        if target is not None:
            return _handle_target_article(
                question,
                target,
                intent,
                action="summary" if wants_summary else "detail",
                max_sentences=parsed.max_sentences,
                stream_qa=stream_qa,
                chat_history=chat_history,
            ), record
        return _outcome(
            intent,
            "Bạn muốn tóm tắt hoặc xem chi tiết bài báo nào? "
            "Hãy tìm một chủ đề trước hoặc nhấn nút **Tóm tắt** trên thẻ bài báo nhé.",
        ), record
    if parsed.relative == "current" and not parsed.is_question and state.last is None:
        return _outcome(
            intent,
            "Hiện chưa có bài báo nào đang được chọn. Bạn hãy tìm kiếm hoặc chọn một bài báo trước nhé.",
        ), record

    # 2. A refinement of the previous turn: new filters, count or length, no new subject.
    last = state.last
    asks_for_new_list = _has_latest_cue(question) or _has_search_cue(question) or _has_topic_search_cue(question)
    if (
        last is not None
        and not parsed.topic_nouns
        and not asks_for_new_list
        and (parsed.has_slots or parsed.refers_to_list or parsed.wants_other)
    ):
        if parsed.max_sentences and last.target is not None and last.intent == "summarization":
            outcome = _handle_target_article(
                question,
                last.target,
                "summarization",
                action="summary",
                max_sentences=parsed.max_sentences,
                stream_qa=stream_qa,
                chat_history=chat_history,
            )
            return outcome, record
        base = state.list_request or last.request
        changes_filters = bool(
            parsed.source or parsed.category or parsed.date_from
            or parsed.exclude_sources or parsed.all_sources
        )
        if base is not None and (changes_filters or parsed.count or parsed.wants_other):
            merged_source = None if parsed.all_sources else (parsed.source or base.source)
            merged_excluded = [] if parsed.all_sources else sorted(
                (set(base.exclude_sources) | set(parsed.exclude_sources)) - {merged_source}
            )
            merged = replace(
                base,
                source=merged_source,
                exclude_sources=merged_excluded,
                category=parsed.category or base.category,
                count=parsed.count or base.count,
                date_from=parsed.date_from or base.date_from,
                date_to=parsed.date_to or base.date_to,
                skip=[],
            )
            repeated = merged.same_filters(state.list_request) and (
                parsed.wants_other or merged.count == state.list_request.count
            )
            if repeated:
                merged.skip = list(state.list_request.skip) + [article_key(a) for a in state.items]
            record.request = merged
            record.topic_words = list(merged.topic_words)
            outcome = _run_list_request(merged, concise_list=concise_list)
            label = "Các bài tiếp theo" if repeated else "Lọc lại"
            return _with_note(outcome, f"*({label}: {merged.describe()})*\n\n"), record

    # 3. Within compared articles or narrowing the current list.
    compared = _compared_articles(state)
    if parsed.refers_to_list and compared and (parsed.topic_nouns or parsed.is_question):
        return _within_compared(
            question,
            parsed,
            compared,
            stream_qa=stream_qa,
            chat_history=chat_history,
        ), record
    if parsed.refers_to_list and parsed.topic_nouns and state.items:
        return _narrow_current_list(parsed, state, concise_list=concise_list), record

    # 4. A question about the news. A question that only sets filters is a list request.
    current = state.current_article()
    asks = (
        (parsed.is_question or _has_question_cue(question))
        and not _has_search_cue(question)
        and not _has_latest_cue(question)
        and not _is_slots_only(parsed)
    )
    if asks and not (parsed.category and _has_topic_search_cue(question)):
        if current is not None and not _has_search_cue(question):
            active_content = get_article_content(article_id=current.get("article_id"), url=current.get("url"))
            if _stays_on_article(parsed, current, active_content):
                outcome = _handle_target_article(
                    question,
                    current,
                    "question_answering",
                    action="qa",
                    preloaded_content=active_content,
                    stream_qa=stream_qa,
                    parsed=parsed,
                    chat_history=chat_history,
                )
                return outcome, record
        points_back = (
            parsed.relative == "current" or parsed.refers_back or not parsed.topic_nouns
            or bool(_carried_sources(question, parsed, state))
        )
        if points_back and last is not None and last.topic_words:
            outcome, record.topic_words = _follow_up_answer(
                question,
                parsed,
                state,
                source=source,
                category=category,
                exclude_sources=exclude_sources,
                stream_qa=stream_qa,
                chat_history=chat_history,
            )
            return outcome, record
        return _question_answer(
            question,
            parsed,
            source=source,
            category=category,
            stream_qa=stream_qa,
            exclude_sources=exclude_sources,
            chat_history=chat_history,
        ), record

    # 5. A list: category, latest news, latest on a topic, or a hybrid search.
    request = ListRequest(
        action="search",
        topic_words=list(parsed.topic_words),
        source=source,
        category=category,
        count=parsed.count,
        date_from=parsed.date_from,
        date_to=parsed.date_to,
        question=search_question,
        exclude_sources=exclude_sources,
    )
    if _has_topic_search_cue(question) or (intent == "topic_search" and parsed.category):
        if parsed.category is None and not parsed.topic_words:
            labels = ", ".join(label.lower() for label in CATEGORY_DISPLAY.values())
            return _outcome(intent, f"Bạn hãy nêu rõ một chuyên mục, ví dụ: {labels}."), record
        if parsed.category is None:
            record.request = replace(request, action="search")
            return _run_list_request(record.request, concise_list=concise_list), record
        record.request = replace(request, action="category")
    elif _has_latest_cue(question) or parsed.date_from is not None or (
        intent in {"latest_news", "latest_topic_search"} and not _has_search_cue(question)
    ):
        record.request = replace(request, action="latest_topic" if parsed.topic_words else "latest")
    elif intent in {"summarization", "article_detail"} and not _has_search_cue(question):
        return _search_then_open(
            question,
            intent,
            source=source,
            category=category,
            exclude_sources=exclude_sources,
            max_sentences=parsed.max_sentences,
            parsed=parsed,
            chat_history=chat_history,
        ), record
    else:
        record.request = request
    if parsed.wants_other and record.request.same_filters(state.list_request):
        record.request.skip = list(state.list_request.skip) + [article_key(a) for a in state.items]
    return _run_list_request(record.request, concise_list=concise_list), record


def _search_then_open(
    question: str,
    intent: str,
    *,
    source: str | None,
    category: str | None,
    exclude_sources: list[str] | None = None,
    max_sentences: int | None = None,
    parsed: ParsedTurn | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """"Tóm tắt bài về X": find the best article about X, then summarize or show it."""
    search_kwargs: dict[str, Any] = {}
    if source is not None:
        search_kwargs["source"] = source
    if category is not None:
        search_kwargs["category"] = category
    if exclude_sources:
        search_kwargs["exclude_sources"] = list(exclude_sources)
    sources = _search_sources(question, **search_kwargs)
    source_item, content = _find_source_with_body(sources)
    if content is None:
        return _outcome(intent, _empty_retrieval_message(intent), sources)
    return _handle_target_article(
        question,
        source_item,
        intent,
        action="summary" if intent == "summarization" else "detail",
        max_sentences=max_sentences,
        preloaded_content=content,
        parsed=parsed,
        chat_history=chat_history,
    )


def respond(
    question: str,
    state: ConversationState,
    *,
    source_filter: str | None = None,
    category_filter: str | None = None,
    concise_list: bool = True,
    stream_qa: bool = True,
    today: date | None = None,
    chat_history: list[dict[str, str]] | None = None,
    user_profile: Any | None = None,
) -> dict[str, Any]:
    """Answer one message and update ``state``."""
    if not question or not question.strip():
        return _outcome("empty", "Bạn hãy nhập yêu cầu cần xử lý.")
    parsed = parse_turn(question, today)
    outcome, record = _decide(
        question,
        parsed,
        state,
        source_filter=source_filter,
        category_filter=category_filter,
        concise_list=concise_list,
        stream_qa=stream_qa,
        chat_history=chat_history,
        user_profile=user_profile,
    )
    record.intent = outcome.get("intent", "")
    print(f"[INTENT] {record.intent} | {question} | {describe_turn(parsed)}")
    state.record(record, outcome)

    sources = outcome.get("sources") or []
    if (
        len(sources) == 1
        and record.intent in {
            "semantic_search",
            "latest_news",
            "latest_topic_search",
            "topic_search",
            "recommendation",
        }
        and not outcome.get("selected_single")
    ):
        state.select(sources[0], "open")
        record.target = sources[0]

    if user_profile is not None:
        if outcome.get("selected_single") and sources:
            record_interaction(user_profile, article=sources[0])
        elif parsed.topic_words and record.intent in {
            "semantic_search",
            "latest_topic_search",
            "question_answering",
        }:
            record_interaction(user_profile, query=" ".join(parsed.topic_words))

    return outcome


def respond_on_article(
    question: str,
    article: dict[str, Any],
    action: str,
    state: ConversationState,
    *,
    stream_qa: bool = True,
    chat_history: list[dict[str, str]] | None = None,
    user_profile: Any | None = None,
) -> dict[str, Any]:
    """A button on an article card: "summarize", "detail", "qa", or "classify" for that article."""
    mapping = {
        "summarize": ("summary", "summarization"),
        "detail": ("detail", "article_detail"),
        "qa": ("qa", "question_answering"),
        "classify": ("classify", "text_classification"),
    }
    handler_action, intent = mapping.get(action, mapping["summarize"])
    parsed = parse_turn(question)
    outcome = _handle_target_article(
        question,
        article,
        intent,
        action=handler_action,
        max_sentences=parsed.max_sentences,
        stream_qa=stream_qa,
        parsed=parsed,
        chat_history=chat_history,
    )
    record = TurnRecord(
        question=question,
        intent=outcome.get("intent", intent),
        topic_words=list(parsed.topic_words),
        max_sentences=parsed.max_sentences,
    )
    state.record(record, outcome)
    if user_profile is not None:
        record_interaction(user_profile, article=article)
    return outcome


def _execute_turn_plan(
    question: str,
    *,
    context_sources: list[dict[str, Any]] | None = None,
    pinned_article: dict[str, Any] | None = None,
    active_article: dict[str, Any] | None = None,
    source_filter: str | None = None,
    category_filter: str | None = None,
    concise_list: bool = False,
    stream_qa: bool = False,
    state: ConversationState | None = None,
    chat_history: list[dict[str, str]] | None = None,
    user_profile: Any | None = None,
) -> dict[str, Any]:
    """Compatibility entry point taking the older separate context values."""
    if state is None:
        state = ConversationState.from_legacy(context_sources, pinned_article, active_article)
    return respond(
        question,
        state,
        source_filter=source_filter,
        category_filter=category_filter,
        concise_list=concise_list,
        stream_qa=stream_qa,
        chat_history=chat_history,
        user_profile=user_profile,
    )


def prepare_turn_response(
    question: str,
    context_sources: list[dict[str, Any]] | None = None,
    pinned_article: dict[str, Any] | None = None,
    active_article: dict[str, Any] | None = None,
    source_filter: str | None = None,
    category_filter: str | None = None,
    concise_list: bool = True,
    state: ConversationState | None = None,
    chat_history: list[dict[str, str]] | None = None,
    user_profile: Any | None = None,
) -> dict[str, Any]:
    """UI-oriented entry point returning either a complete answer or a live answer stream."""
    return _execute_turn_plan(
        question,
        context_sources=context_sources,
        pinned_article=pinned_article,
        active_article=active_article,
        source_filter=source_filter,
        category_filter=category_filter,
        concise_list=concise_list,
        stream_qa=True,
        state=state,
        chat_history=chat_history,
        user_profile=user_profile,
    )


def handle_intent(
    question: str,
    context_sources: list[dict[str, Any]] | None = None,
    pinned_article: dict[str, Any] | None = None,
    source_filter: str | None = None,
    category_filter: str | None = None,
    active_article: dict[str, Any] | None = None,
    concise_list: bool = False,
    state: ConversationState | None = None,
    chat_history: list[dict[str, str]] | None = None,
    user_profile: Any | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Dự đoán ý định và điều phối tới chức năng phù hợp."""
    outcome = _execute_turn_plan(
        question,
        context_sources=context_sources,
        pinned_article=pinned_article,
        active_article=active_article,
        source_filter=source_filter,
        category_filter=category_filter,
        concise_list=concise_list,
        stream_qa=False,
        state=state,
        chat_history=chat_history,
        user_profile=user_profile,
    )
    return outcome["answer"], outcome["sources"]
