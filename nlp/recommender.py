"""Lightweight article and profile-based news recommendations."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from config import CATEGORY_DISPLAY
from database.repository import get_latest_articles, search_fts_articles

_MAX_VIEWED_ARTICLES = 30
_MAX_TOPIC_QUERIES = 15

_WORD_RE = re.compile(r"[0-9a-zA-ZÀ-ỹĐđ]+")
_DISPLAY_TO_SLUG = {label.casefold(): slug for slug, label in CATEGORY_DISPLAY.items()}

_STOPWORDS = {
    "và", "của", "cho", "về", "tại", "trong", "ngoài", "đã", "đang", "sẽ",
    "có", "được", "những", "các", "một", "vài", "nào", "gì", "sao", "thế",
    "hãy", "giúp", "tôi", "mình", "bạn", "theo", "bài", "báo", "viết", "tin",
    "tức", "này", "đó", "với", "từ", "trên", "cũng", "như", "khi", "sau",
    "trước", "vì", "nên", "nhưng", "hoặc", "đến", "tới", "qua", "lại", "ra",
    "vào", "lên", "xuống", "nhiều", "hơn", "nhất", "rất", "đang", "vừa",
    "mới", "còn", "đều", "là", "bị", "do", "tại", "bởi", "không", "chưa",
    "tìm", "kiếm", "xem", "đọc", "tóm", "tắt", "gợi", "ý", "đề", "xuất",
    "tương", "tự", "liên", "quan", "hôm", "nay", "ngày", "tháng", "năm",
}


@dataclass
class UserProfile:
    """Session-level reading and search preferences for personalized recommendations."""

    viewed_article_ids: list[str] = field(default_factory=list)
    viewed_titles: list[str] = field(default_factory=list)
    category_counts: dict[str, int] = field(default_factory=dict)
    topic_queries: list[str] = field(default_factory=list)


def _canonical_category(category: str | None) -> str:
    value = str(category or "").strip()
    if not value:
        return ""
    lowered = value.casefold()
    if lowered in CATEGORY_DISPLAY:
        return lowered
    return _DISPLAY_TO_SLUG.get(lowered, value)


def _article_identity(article: dict[str, Any]) -> tuple[str, str, str]:
    aid = str(article.get("article_id") or "").strip()
    url = str(article.get("url") or "").strip()
    title = str(article.get("title") or "").strip().casefold()
    return aid, url, title


def _extract_keywords(text: str, *, limit: int = 8) -> list[str]:
    tokens = _WORD_RE.findall((text or "").casefold())
    stats = None
    try:
        from nlp.keyword_stats import KEYWORD_STATS_PATH, get_keyword_stats

        if KEYWORD_STATS_PATH.exists():
            stats = get_keyword_stats()
    except Exception:
        stats = None

    keywords: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if len(token) < 2 or token.isdigit() or token in _STOPWORDS or token in seen:
            continue
        if stats is not None and (stats.is_function_word(token) or stats.is_command_word(token)):
            continue
        seen.add(token)
        keywords.append(token)
        if len(keywords) >= limit:
            break
    return keywords


def record_interaction(
    profile: UserProfile | None,
    article: dict[str, Any] | None = None,
    query: str = "",
    weight: int = 1,
) -> UserProfile:
    """Update and return ``UserProfile`` from an article view/action or topic query."""
    if profile is None:
        profile = UserProfile()

    step = max(1, int(weight))

    if isinstance(article, dict):
        article_id = str(article.get("article_id") or "").strip()
        if article_id:
            profile.viewed_article_ids = [
                item for item in profile.viewed_article_ids if item != article_id
            ]
            profile.viewed_article_ids.append(article_id)
            profile.viewed_article_ids = profile.viewed_article_ids[-_MAX_VIEWED_ARTICLES:]

        title = " ".join(str(article.get("title") or "").split()).strip()
        if title:
            profile.viewed_titles = [
                item for item in profile.viewed_titles if item.casefold() != title.casefold()
            ]
            profile.viewed_titles.append(title)
            profile.viewed_titles = profile.viewed_titles[-_MAX_VIEWED_ARTICLES:]

        category = _canonical_category(article.get("category"))
        if category:
            profile.category_counts[category] = profile.category_counts.get(category, 0) + step

    clean_query = " ".join(str(query or "").split()).strip()
    if clean_query:
        profile.topic_queries = [
            item for item in profile.topic_queries if item.casefold() != clean_query.casefold()
        ]
        profile.topic_queries.append(clean_query)
        profile.topic_queries = profile.topic_queries[-_MAX_TOPIC_QUERIES:]

    return profile


def _collect_unique(
    candidates: list[dict[str, Any]],
    *,
    limit: int,
    excluded_ids: set[str],
    excluded_urls: set[str],
    excluded_titles: set[str],
    output: list[dict[str, Any]],
) -> None:
    for item in candidates:
        aid, url, title = _article_identity(item)
        if (aid and aid in excluded_ids) or (url and url in excluded_urls) or (title and title in excluded_titles):
            continue
        if aid:
            excluded_ids.add(aid)
        if url:
            excluded_urls.add(url)
        if title:
            excluded_titles.add(title)
        output.append(item)
        if len(output) >= limit:
            break


def _build_source_filters(
    source: str | None,
    exclude_sources: tuple[str, ...] | list[str],
) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    if source:
        filters["source"] = source
    excluded_list = [item for item in (exclude_sources or ()) if item and item != source]
    if excluded_list:
        filters["exclude_sources"] = tuple(excluded_list)
    return filters


def recommend_for_article(
    article: dict[str, Any],
    limit: int = 3,
    exclude_ids: set[str] | None = None,
    *,
    source: str | None = None,
    category: str | None = None,
    exclude_sources: tuple[str, ...] | list[str] = (),
) -> list[dict[str, Any]]:
    """Recommend similar articles using fast keyword matching with category fallback."""
    if not article or limit <= 0:
        return []

    excluded_ids = {str(x).strip() for x in (exclude_ids or set()) if str(x).strip()}
    excluded_urls: set[str] = set()
    excluded_titles: set[str] = set()

    src_id, src_url, src_title = _article_identity(article)
    if src_id:
        excluded_ids.add(src_id)
    if src_url:
        excluded_urls.add(src_url)
    if src_title:
        excluded_titles.add(src_title)

    explicit_category = _canonical_category(category) or None
    effective_category = explicit_category or _canonical_category(article.get("category")) or None
    extra_filters = _build_source_filters(source, exclude_sources)

    title_text = str(article.get("title") or "")
    sapo_text = str(article.get("sapo") or "")
    title_terms = _extract_keywords(title_text, limit=5)
    all_terms = title_terms + [t for t in _extract_keywords(sapo_text, limit=4) if t not in title_terms]
    all_terms = all_terms[:6]

    recommendations: list[dict[str, Any]] = []
    fetch_limit = limit + len(excluded_ids) + 5

    if all_terms:
        try:
            hits = search_fts_articles(
                all_terms,
                limit=fetch_limit,
                category=effective_category,
                include_body=False,
                **extra_filters,
            )
            _collect_unique(
                hits,
                limit=limit,
                excluded_ids=excluded_ids,
                excluded_urls=excluded_urls,
                excluded_titles=excluded_titles,
                output=recommendations,
            )
        except Exception:
            pass

    if len(recommendations) < limit and title_terms:
        try:
            hits = search_fts_articles(
                title_terms[:3],
                limit=fetch_limit,
                category=explicit_category,
                include_body=False,
                **extra_filters,
            )
            _collect_unique(
                hits,
                limit=limit,
                excluded_ids=excluded_ids,
                excluded_urls=excluded_urls,
                excluded_titles=excluded_titles,
                output=recommendations,
            )
        except Exception:
            pass

    if len(recommendations) < limit:
        try:
            latest, _, _ = get_latest_articles(
                limit=limit + 5,
                category=effective_category,
                **extra_filters,
            )
            _collect_unique(
                latest,
                limit=limit,
                excluded_ids=excluded_ids,
                excluded_urls=excluded_urls,
                excluded_titles=excluded_titles,
                output=recommendations,
            )
        except Exception:
            pass

    if len(recommendations) < limit and effective_category is not None and explicit_category is None:
        try:
            latest_any, _, _ = get_latest_articles(limit=limit + 5, **extra_filters)
            _collect_unique(
                latest_any,
                limit=limit,
                excluded_ids=excluded_ids,
                excluded_urls=excluded_urls,
                excluded_titles=excluded_titles,
                output=recommendations,
            )
        except Exception:
            pass

    return recommendations[:limit]


def recommend_for_profile(
    profile: UserProfile | None,
    limit: int = 4,
    *,
    source: str | None = None,
    category: str | None = None,
    exclude_sources: tuple[str, ...] | list[str] = (),
) -> tuple[list[dict[str, Any]], str]:
    """Recommend unread articles tailored to ``profile``, or diverse latest news on cold start."""
    if limit <= 0:
        return [], "Tin nổi bật hôm nay"

    excluded_ids = (
        {str(x).strip() for x in profile.viewed_article_ids if str(x).strip()}
        if profile is not None
        else set()
    )
    excluded_urls: set[str] = set()
    excluded_titles = (
        {str(t).strip().casefold() for t in profile.viewed_titles if str(t).strip()}
        if profile is not None
        else set()
    )

    explicit_cat = _canonical_category(category) or None
    extra_filters = _build_source_filters(source, exclude_sources)

    has_history = bool(
        profile is not None
        and (profile.category_counts or profile.topic_queries or profile.viewed_titles)
    )

    recommendations: list[dict[str, Any]] = []

    if not has_history or profile is None:
        target_cats = [explicit_cat] if explicit_cat else list(CATEGORY_DISPLAY)
        per_bucket = max(2, (limit + len(target_cats) - 1) // max(1, len(target_cats)))
        buckets: list[list[dict[str, Any]]] = []
        for cat in target_cats:
            try:
                items, _, _ = get_latest_articles(limit=per_bucket, category=cat, **extra_filters)
                if items:
                    buckets.append(items)
            except Exception:
                continue

        round_idx = 0
        while len(recommendations) < limit and any(round_idx < len(b) for b in buckets):
            for bucket in buckets:
                if round_idx < len(bucket):
                    _collect_unique(
                        [bucket[round_idx]],
                        limit=limit,
                        excluded_ids=excluded_ids,
                        excluded_urls=excluded_urls,
                        excluded_titles=excluded_titles,
                        output=recommendations,
                    )
                    if len(recommendations) >= limit:
                        break
            round_idx += 1

        if len(recommendations) < limit:
            try:
                fallback_kwargs: dict[str, Any] = {"limit": limit + 5, **extra_filters}
                if explicit_cat:
                    fallback_kwargs["category"] = explicit_cat
                fallback, _, _ = get_latest_articles(**fallback_kwargs)
                _collect_unique(
                    fallback,
                    limit=limit,
                    excluded_ids=excluded_ids,
                    excluded_urls=excluded_urls,
                    excluded_titles=excluded_titles,
                    output=recommendations,
                )
            except Exception:
                pass

        if explicit_cat:
            cat_label = CATEGORY_DISPLAY.get(explicit_cat, explicit_cat)
            return recommendations[:limit], f"Tin nổi bật chuyên mục {cat_label}"
        return recommendations[:limit], "Tin nổi bật hôm nay"

    sorted_categories = sorted(
        profile.category_counts.items(),
        key=lambda item: (-item[1], item[0]),
    )
    top_categories = [cat for cat, _ in sorted_categories[:2]]

    # 1. Recent searched topics first if available.
    recent_queries = list(reversed(profile.topic_queries[-3:]))
    for query in recent_queries:
        if len(recommendations) >= limit:
            break
        terms = _extract_keywords(query, limit=4)
        if not terms:
            continue
        try:
            search_kwargs: dict[str, Any] = {
                "limit": limit + 4,
                "include_body": False,
                **extra_filters,
            }
            if explicit_cat:
                search_kwargs["category"] = explicit_cat
            hits = search_fts_articles(terms, **search_kwargs)
            _collect_unique(
                hits,
                limit=limit,
                excluded_ids=excluded_ids,
                excluded_urls=excluded_urls,
                excluded_titles=excluded_titles,
                output=recommendations,
            )
        except Exception:
            pass

    # 2. Top preferred categories (or explicit category filter).
    bucket_categories = [explicit_cat] if explicit_cat else top_categories
    if len(recommendations) < limit and bucket_categories:
        cat_buckets: list[list[dict[str, Any]]] = []
        for cat in bucket_categories:
            try:
                items, _, _ = get_latest_articles(limit=limit + 5, category=cat, **extra_filters)
                if items:
                    cat_buckets.append(items)
            except Exception:
                continue
        round_idx = 0
        while len(recommendations) < limit and any(round_idx < len(b) for b in cat_buckets):
            for bucket in cat_buckets:
                if round_idx < len(bucket):
                    _collect_unique(
                        [bucket[round_idx]],
                        limit=limit,
                        excluded_ids=excluded_ids,
                        excluded_urls=excluded_urls,
                        excluded_titles=excluded_titles,
                        output=recommendations,
                    )
                    if len(recommendations) >= limit:
                        break
            round_idx += 1

    # 3. Title-based keyword similarity when only viewed titles exist.
    if len(recommendations) < limit and profile.viewed_titles:
        for title in reversed(profile.viewed_titles[-3:]):
            if len(recommendations) >= limit:
                break
            terms = _extract_keywords(title, limit=4)
            if not terms:
                continue
            try:
                title_kwargs: dict[str, Any] = {
                    "limit": limit + 4,
                    "include_body": False,
                    **extra_filters,
                }
                if explicit_cat:
                    title_kwargs["category"] = explicit_cat
                hits = search_fts_articles(terms, **title_kwargs)
                _collect_unique(
                    hits,
                    limit=limit,
                    excluded_ids=excluded_ids,
                    excluded_urls=excluded_urls,
                    excluded_titles=excluded_titles,
                    output=recommendations,
                )
            except Exception:
                pass

    # 4. General latest fallback.
    if len(recommendations) < limit:
        try:
            latest_kwargs: dict[str, Any] = {"limit": limit + 8, **extra_filters}
            if explicit_cat:
                latest_kwargs["category"] = explicit_cat
            fallback, _, _ = get_latest_articles(**latest_kwargs)
            _collect_unique(
                fallback,
                limit=limit,
                excluded_ids=excluded_ids,
                excluded_urls=excluded_urls,
                excluded_titles=excluded_titles,
                output=recommendations,
            )
        except Exception:
            pass

    if explicit_cat:
        caption = f"Gợi ý theo chuyên mục {CATEGORY_DISPLAY.get(explicit_cat, explicit_cat)}"
    elif top_categories:
        labels = [CATEGORY_DISPLAY.get(cat, cat) for cat in top_categories]
        caption = f"Dựa trên mối quan tâm của bạn về {', '.join(labels)}"
    elif profile.topic_queries:
        latest_topic = profile.topic_queries[-1]
        if len(latest_topic) > 40:
            latest_topic = latest_topic[:37].rstrip() + "..."
        caption = f"Dựa trên chủ đề bạn đã tìm về {latest_topic}"
    else:
        caption = "Gợi ý bài viết tương tự nội dung bạn đã đọc"

    return recommendations[:limit], caption
