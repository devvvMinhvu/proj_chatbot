"""Unified, low-latency Streamlit interface for the Vietnamese News Assistant."""

from __future__ import annotations

import base64
import copy
import queue
import time
import uuid
from pathlib import Path
from typing import Any

import av
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from config import (
    CATEGORY_DISPLAY,
    SOURCE_DISPLAY,
    VOICE_RECONNECT_TIMEOUT_SECONDS,
    VOICE_SAMPLE_RATE,
    VOICE_SERVER_USE_STUN,
)
from database.repository import get_article_content, get_article_count, get_latest_articles
from nlp.conversation_state import ConversationState, ListRequest
from nlp.intent_handler import (
    _format_latest_news,
    prepare_turn_response,
    respond_on_article,
)
from nlp.recommender import (
    UserProfile,
    recommend_for_article,
    recommend_for_profile,
    record_interaction,
)
from voice.reading_text import build_reading_text
from voice.speech_to_text import SpeechRecognitionError, pcm_to_wav, transcribe_audio
from voice.text_to_speech import DEFAULT_VOICE, FALLBACK_VOICE, MAX_CHUNK_CHARS
from voice.vad import HandsFreeVAD
from voice.tts_background import (
    cancel_tts_task,
    poll_tts_events,
    release_tts_task,
    submit_tts_task,
)

# ============================================================
# 1. CẤU HÌNH TRANG, PHONG CÁCH GIAO DIỆN & HẰNG SỐ
# ============================================================
st.set_page_config(
    page_title="Trợ lý đọc báo thông minh",
    page_icon=":material/newspaper:",
    # A centered reading column suits a chat about articles better than full width.
    layout="centered",
)

# Colors, fonts and radii live in .streamlit/config.toml. The CSS left here only
# aligns a heading that opens an assistant reply with the avatar beside it, and
# left-aligns the sidebar's headline buttons (via the container's key class).
st.markdown(
    """
    <style>
    .st-key-sidebar_recs button {
        justify-content: flex-start;
        text-align: left;
    }
    .st-key-sidebar_recs button p {
        text-align: left;
    }
    [data-testid="stChatMessageContent"] h1:first-child,
    [data-testid="stChatMessageContent"] h2:first-child,
    [data-testid="stChatMessageContent"] h3:first-child,
    [data-testid="stChatMessageContent"] h4:first-child,
    [data-testid="stChatMessageContent"] p:first-child {
        margin-top: 0 !important;
        padding-top: 0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CHAT_AVATARS = {"user": ":material/person:", "assistant": ":material/auto_stories:"}
_WEEKDAYS_VI = ("Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật")

DEFAULT_CATEGORY_LABEL = "Tất cả chuyên mục"
DEFAULT_SOURCE_LABEL = "Tất cả báo"

SOURCE_LABELS: dict[str, str | None] = {
    DEFAULT_SOURCE_LABEL: None,
    **{label: slug for slug, label in SOURCE_DISPLAY.items()},
}
CATEGORY_LABELS: dict[str, str | None] = {
    DEFAULT_CATEGORY_LABEL: None,
    **{label: slug for slug, label in CATEGORY_DISPLAY.items()},
}
_CATEGORY_ICONS = {
    "news": ":material/public:",
    "economy": ":material/trending_up:",
    "tech": ":material/memory:",
    "entertainment": ":material/movie:",
    "sports": ":material/sports_soccer:",
}
BROWSE_NEWS_LIMIT = 10

MODES = ("Văn bản", "Nhấn để nói", "Hội thoại rảnh tay")

SAMPLE_RATE = VOICE_SAMPLE_RATE
VOICE_POLL_INTERVAL = 0.5
TTS_POLL_INTERVAL = 0.35
TTS_ACTIVE_STATES = {"queued", "generating", "playing", "fallback_playing"}


@st.cache_resource(show_spinner=False)
def initialize_system() -> dict[str, int]:
    """Khởi tạo và nạp sẵn dữ liệu tìm kiếm cùng mô hình ngôn ngữ ngay khi mở ứng dụng."""
    from nlp.intent_classifier import load_model as load_intent_model
    from nlp.keyword_stats import get_keyword_stats
    from nlp.semantic_search import get_embedding_model
    from nlp.vector_store import load_vector_database

    article_count = int(get_article_count())
    index, _ = load_vector_database()
    vector_count = int(index.ntotal)

    try:
        get_embedding_model()
    except Exception as exc:
        print("[STARTUP] Không thể nạp sẵn mô hình nhúng:", repr(exc))

    try:
        load_intent_model()
        get_keyword_stats()
    except Exception as exc:
        print("[STARTUP] Không thể nạp sẵn bộ phân loại ý định:", repr(exc))

    return {"article_count": article_count, "vector_count": vector_count}


@st.cache_data(show_spinner=False, max_entries=64)
def cached_article_summary(article_id: str, body: str) -> str:
    """Cache bản tóm tắt theo article_id để dùng chung giữa trò chuyện và hộp thoại đọc bài."""
    from processing.summarizer import summarize

    return summarize(body, article_id=article_id)


@st.cache_data(show_spinner=False, max_entries=64)
def cached_article_category(article_key: str, title: str, sapo: str, body: str) -> dict[str, Any]:
    """Cache kết quả phân loại chủ đề theo article_key."""
    from nlp.text_classifier import predict_category

    return predict_category(title=title, sapo=sapo, body=body, backend="auto")


@st.cache_resource
def get_tts_audio_queue_component():
    """Load the browser-side player that queues WAV segments sequentially."""
    component_dir = Path(__file__).resolve().parent / "voice" / "audio_queue_component"
    if not (component_dir / "index.html").is_file():
        raise FileNotFoundError(
            f"Không tìm thấy trình phát âm thanh: {component_dir / 'index.html'}"
        )
    return components.declare_component(
        "news_assistant_tts_audio_queue",
        path=str(component_dir),
    )


def _reset_filters() -> None:
    """Reset sidebar category and source filters safely inside a widget callback."""
    st.session_state.filter_category_label = DEFAULT_CATEGORY_LABEL
    st.session_state.filter_source_label = DEFAULT_SOURCE_LABEL


def _clear_tts_audio_payload(container: dict[str, Any]) -> None:
    """Release buffered WAV bytes from session state once playback ends or cancels."""
    container["tts_segments"] = []
    container.pop("tts_combined_audio", None)


def _on_dialog_dismiss() -> None:
    """Clean up article dialog state and stop dialog playback when the modal closes."""
    dialog_tts = st.session_state.get("dialog_tts")
    if isinstance(dialog_tts, dict):
        task_id = dialog_tts.get("tts_task_id")
        if task_id and dialog_tts.get("tts_status") in TTS_ACTIVE_STATES:
            cancel_tts_task(task_id)
        _clear_tts_audio_payload(dialog_tts)
    st.session_state.dialog_tts = None
    st.session_state.dialog_article_override = None
    st.session_state.dialog_ui_state = None
    st.session_state.dialog_last_recorded_id = None


def _record_user_interaction(
    article: dict[str, Any] | None = None,
    query: str = "",
    weight: int = 1,
) -> None:
    """Update the in-session reader profile with viewed or queried topics."""
    profile = st.session_state.get("user_profile")
    if not isinstance(profile, UserProfile):
        profile = UserProfile()
    st.session_state.user_profile = record_interaction(
        profile,
        article=article,
        query=query,
        weight=weight,
    )


def _build_chat_history(messages: list[dict[str, Any]], max_turns: int = 4) -> list[dict[str, str]]:
    """Build recent user/assistant conversation turns for contextual follow-ups."""
    history: list[dict[str, str]] = []
    for msg in messages:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue
        if role == "assistant" and msg.get("intent") == "error":
            continue
        history.append({"role": role, "content": content})
    return history[-(max_turns * 2):]


# ============================================================
# 2. HỘP THOẠI ĐỌC BÀI BÁO & STREAMING TTS TRONG MODAL
# ============================================================
def _sync_tts_state_container(container: dict[str, Any]) -> tuple[bool, bool]:
    """Drain background TTS events into a message or dialog dict.

    Returns ``(changed, reached_terminal)``.
    """
    changed = False
    reached_terminal = False
    now = time.monotonic()

    if (
        container.get("tts_status") == "fallback_playing"
        and now >= float(st.session_state.get("voice_mute_until", 0.0))
    ):
        container["tts_status"] = "finished"
        _clear_tts_audio_payload(container)
        return True, True

    task_id = container.get("tts_task_id")
    status = container.get("tts_status")
    if not task_id or status not in {"queued", "generating", "playing", "cancelled"}:
        return changed, reached_terminal

    for event in poll_tts_events(task_id):
        event_type = event.get("type")
        if event_type == "started":
            if container.get("tts_status") != "cancelled":
                container["tts_status"] = "generating"
                changed = True
        elif event_type == "progress":
            if container.get("tts_status") != "cancelled":
                container["tts_progress"] = {
                    "completed_chunks": event.get("completed_chunks", 0),
                    "total_chunks": event.get("total_chunks", 0),
                }
                container["tts_status"] = "generating"
                changed = True
        elif event_type == "audio_segment":
            if container.get("tts_status") != "cancelled":
                segment_bytes = event.get("audio_bytes", b"")
                if segment_bytes:
                    if not container.get("tts_first_segment_at"):
                        container["tts_first_segment_at"] = time.monotonic()
                    segment_index = len(container.setdefault("tts_segments", [])) + 1
                    container["tts_segments"].append(
                        {
                            "id": f"{task_id}-{segment_index}",
                            "audio_b64": base64.b64encode(segment_bytes).decode("ascii"),
                            "duration_seconds": float(event.get("duration_seconds", 0.0)),
                            "mime_type": event.get("mime_type", "audio/wav"),
                        }
                    )
                    container["tts_status"] = "generating"
                    changed = True
        elif event_type == "completed":
            result = event.get("result")
            if container.get("tts_status") != "cancelled" and result is not None:
                if result.audio_bytes:
                    container["tts_combined_audio"] = result.audio_bytes
                if container.get("tts_segments"):
                    container["tts_status"] = (
                        "fallback_playing"
                        if container.get("tts_component_failed")
                        else "playing"
                    )
                    first_at = float(container.get("tts_first_segment_at", time.monotonic()))
                    elapsed = max(0.0, time.monotonic() - first_at)
                    remaining = max(0.0, result.duration_seconds - elapsed)
                    st.session_state.voice_mute_until = time.monotonic() + remaining + 1.5
                else:
                    container["tts_status"] = "failed"
                    container["tts_error"] = "Hiện chưa thể tạo âm thanh đọc cho nội dung này."
                    _clear_tts_audio_payload(container)
                    reached_terminal = True
                if result.failed_segments:
                    container["tts_warning"] = (
                        "Một số đoạn chưa thể đọc tự động."
                    )
                changed = True
            release_tts_task(task_id)
        elif event_type == "failed":
            if container.get("tts_status") != "cancelled":
                has_segments = bool(container.get("tts_segments"))
                container["tts_status"] = "playing" if has_segments else "failed"
                container["tts_error"] = "Hiện chưa thể tạo giọng đọc cho nội dung này."
                if not has_segments:
                    _clear_tts_audio_payload(container)
                    reached_terminal = True
                changed = True
            release_tts_task(task_id)
        elif event_type == "cancelled":
            _clear_tts_audio_payload(container)
            release_tts_task(task_id)
            reached_terminal = True

    return changed, reached_terminal


def _render_streaming_tts_widget(container: dict[str, Any], *, key_prefix: str) -> bool:
    """Render the sequential browser audio queue widget for a message/dialog dict.

    Returns ``True`` when playback transitions into a terminal state.
    """
    reached_terminal = False
    task_id = container.get("tts_task_id")
    audio_segments = container.get("tts_segments", [])
    tts_status = container.get("tts_status")
    component_rendered = False

    if audio_segments and tts_status != "cancelled" and not container.get("tts_component_failed"):
        try:
            audio_queue_component = get_tts_audio_queue_component()
            component_value = audio_queue_component(
                task_id=task_id or key_prefix,
                segments=[
                    {
                        "id": item["id"],
                        "audio_b64": item["audio_b64"],
                        "mime_type": item.get("mime_type", "audio/wav"),
                    }
                    for item in audio_segments
                ],
                is_complete=tts_status in {"playing", "finished", "partial"},
                autoplay=tts_status != "finished",
                key=f"{key_prefix}_{task_id or 'idle'}",
                default=None,
            )
            component_rendered = True
            if isinstance(component_value, dict) and component_value.get("task_id") == task_id:
                reported = component_value.get("status")
                if reported == "finished" and tts_status != "finished":
                    container["tts_status"] = "finished"
                    _clear_tts_audio_payload(container)
                    st.session_state.voice_mute_until = 0.0
                    reached_terminal = True
                elif reported == "stopped" and tts_status != "cancelled":
                    if task_id:
                        cancel_tts_task(task_id)
                    container["tts_status"] = "cancelled"
                    container["tts_autoplay"] = False
                    _clear_tts_audio_payload(container)
                    st.session_state.voice_mute_until = 0.0
                    reached_terminal = True
        except Exception as exc:
            print("Không thể hiển thị trình phát âm thanh:", repr(exc))
            container["tts_component_failed"] = True
            if container.get("tts_combined_audio"):
                container["tts_status"] = "fallback_playing"

    tts_status = container.get("tts_status")
    if container.get("tts_component_failed") and container.get("tts_combined_audio"):
        st.audio(container["tts_combined_audio"], format="audio/wav", autoplay=True)

    if not component_rendered and tts_status in {"queued", "generating"}:
        progress = container.get("tts_progress") or {}
        completed = int(progress.get("completed_chunks", 0))
        total = int(progress.get("total_chunks", 0))
        st.caption(
            f"Đang chuẩn bị giọng đọc ({completed}/{total} đoạn)..."
            if total
            else "Đang chuẩn bị giọng đọc..."
        )

    if container.get("tts_error"):
        st.warning(container["tts_error"], icon=":material/warning:")
    if container.get("tts_warning"):
        st.warning(container["tts_warning"], icon=":material/warning:")

    return reached_terminal


def _start_tts_for_container(
    container: dict[str, Any],
    speech_text: str,
    *,
    voice: str = DEFAULT_VOICE,
) -> None:
    """Attach and launch a non-blocking streaming TTS background task."""
    if not speech_text or not speech_text.strip():
        return
    task_id = str(uuid.uuid4())
    container.update(
        {
            "tts_autoplay": True,
            "tts_status": "queued",
            "tts_segments": [],
            "tts_task_id": task_id,
            "tts_progress": {"completed_chunks": 0, "total_chunks": 0},
        }
    )
    container.pop("tts_error", None)
    container.pop("tts_warning", None)
    container.pop("tts_combined_audio", None)
    container.pop("tts_component_failed", None)
    container.pop("tts_first_segment_at", None)
    try:
        submit_tts_task(
            task_id,
            speech_text,
            voice=voice or DEFAULT_VOICE,
            fallback_voice=FALLBACK_VOICE,
            max_chunk_chars=MAX_CHUNK_CHARS,
        )
    except Exception as exc:
        print("Không thể khởi tạo tác vụ đọc:", repr(exc))
        container["tts_status"] = "failed"
        container["tts_error"] = "Hiện chưa thể tạo giọng đọc cho nội dung này."
        container["tts_autoplay"] = False


@st.dialog(
    "Chi tiết bài báo",
    width="large",
    icon=":material/newspaper:",
    on_dismiss=_on_dialog_dismiss,
)
def show_article_dialog(source_item: dict[str, Any], mode: str = "read") -> None:
    active_source = st.session_state.get("dialog_article_override") or source_item
    content = get_article_content(
        article_id=active_source.get("article_id"),
        url=active_source.get("url"),
    )
    if content is None:
        st.warning("Không tìm thấy nội dung bài báo này.", icon=":material/warning:")
        return

    title = content.get("title") or active_source.get("title") or "Không có tiêu đề"
    src_slug = content.get("source") or active_source.get("source") or ""
    cat_slug = content.get("category") or active_source.get("category") or ""
    published = (
        content.get("published_at_display")
        or active_source.get("published_at_display")
        or content.get("published_at")
        or active_source.get("published_at")
        or ""
    )
    url = content.get("url") or active_source.get("url") or ""
    sapo = (content.get("sapo") or "").strip()
    body = (content.get("body") or "").strip()
    article_key = str(content.get("article_id") or url or title)

    predicted_info: dict[str, Any] | None = None
    if not cat_slug and (title or sapo or body):
        try:
            predicted_info = cached_article_category(article_key, title, sapo, body)
            cat_slug = str(predicted_info.get("category") or "").strip()
        except Exception:
            predicted_info = None

    enriched_article = dict(active_source)
    if cat_slug and not enriched_article.get("category"):
        enriched_article["category"] = cat_slug

    if st.session_state.get("dialog_last_recorded_id") != article_key:
        _record_user_interaction(article=enriched_article, weight=1)
        st.session_state.dialog_last_recorded_id = article_key

    dialog_ui_state = st.session_state.get("dialog_ui_state")
    if not isinstance(dialog_ui_state, dict) or dialog_ui_state.get("article_key") != article_key:
        dialog_ui_state = {
            "article_key": article_key,
            "show_summary": (mode == "summarize"),
            "show_topic": False,
        }
        st.session_state.dialog_ui_state = dialog_ui_state

    dialog_tts = st.session_state.get("dialog_tts")
    if not isinstance(dialog_tts, dict) or dialog_tts.get("article_key") != article_key:
        dialog_tts = {"article_key": article_key}
        st.session_state.dialog_tts = dialog_tts

    st.subheader(title)

    cat_display = ""
    if predicted_info and predicted_info.get("category_display"):
        cat_display = str(predicted_info["category_display"])
    elif cat_slug:
        cat_display = CATEGORY_DISPLAY.get(cat_slug, cat_slug)

    meta_parts = [SOURCE_DISPLAY.get(src_slug, src_slug or "Không rõ nguồn")]
    if cat_display:
        meta_parts.append(cat_display)
    if published:
        meta_parts.append(published)
    st.caption("  •  ".join(meta_parts))

    speakable_text = body or sapo
    is_tts_active = dialog_tts.get("tts_status") in TTS_ACTIVE_STATES

    bar_cols = st.columns(5 if url.startswith(("https://", "http://")) else 4)
    with bar_cols[0]:
        if st.button(
            "Tóm tắt nhanh",
            key=f"dlg_sum_{article_key}",
            icon=":material/auto_awesome:",
            use_container_width=True,
        ):
            dialog_ui_state["show_summary"] = not dialog_ui_state.get("show_summary", False)
    with bar_cols[1]:
        if st.button(
            "Phân loại chủ đề",
            key=f"dlg_topic_{article_key}",
            icon=":material/label:",
            use_container_width=True,
        ):
            dialog_ui_state["show_topic"] = not dialog_ui_state.get("show_topic", False)
    with bar_cols[2]:
        if speakable_text:
            if is_tts_active:
                if st.button(
                    "Dừng đọc",
                    key=f"dlg_stop_{article_key}",
                    icon=":material/stop:",
                    use_container_width=True,
                ):
                    if dialog_tts.get("tts_task_id"):
                        cancel_tts_task(dialog_tts["tts_task_id"])
                    dialog_tts["tts_status"] = "cancelled"
                    _clear_tts_audio_payload(dialog_tts)
                    st.rerun(scope="fragment")
            else:
                if st.button(
                    "Nghe bài báo",
                    key=f"dlg_tts_{article_key}",
                    icon=":material/volume_up:",
                    use_container_width=True,
                ):
                    cancel_active_tts()
                    dialog_tts = {"article_key": article_key}
                    st.session_state.dialog_tts = dialog_tts
                    speech_script = build_reading_text(f"{title}. {speakable_text}")
                    _start_tts_for_container(
                        dialog_tts,
                        speech_script,
                        voice=DEFAULT_VOICE,
                    )
                    st.rerun(scope="fragment")
    with bar_cols[3]:
        if st.button(
            "Ghim hỏi tiếp",
            key=f"dlg_pin_{article_key}",
            icon=":material/chat_bubble:",
            use_container_width=True,
        ):
            _on_dialog_dismiss()
            st.session_state.pinned_article = dict(enriched_article)
            st.session_state.active_article = dict(enriched_article)
            st.session_state.conv_state.select(enriched_article, "pin")
            st.session_state.toast_notice = f"Đã ghim bài: {_short_title(title, 52)}"
            st.rerun()
    if len(bar_cols) > 4:
        with bar_cols[4]:
            st.link_button(
                "Mở bài gốc",
                url,
                icon=":material/open_in_new:",
                use_container_width=True,
            )

    if dialog_ui_state.get("show_summary"):
        target_text = body or sapo
        if not target_text:
            st.warning("Bài báo chưa có nội dung để tóm tắt.", icon=":material/warning:")
        else:
            with st.spinner("Đang tóm tắt nội dung..."):
                summary = cached_article_summary(article_key, target_text)
            if summary and summary.strip():
                st.info(
                    f"**Tóm tắt nhanh:**\n\n{summary.strip()}",
                    icon=":material/auto_awesome:",
                )
            else:
                st.warning("Chưa thể tạo bản tóm tắt cho bài báo này.", icon=":material/warning:")

    if dialog_ui_state.get("show_topic"):
        if not (title or sapo or body):
            st.warning("Bài báo chưa có đủ nội dung để phân loại.", icon=":material/warning:")
        else:
            try:
                if predicted_info is None:
                    with st.spinner("Đang phân loại chủ đề..."):
                        predicted_info = cached_article_category(article_key, title, sapo, body)
                pred_slug = str(predicted_info.get("category") or "").strip()
                pred_label = str(
                    predicted_info.get("category_display")
                    or CATEGORY_DISPLAY.get(pred_slug, pred_slug or "Chưa xác định")
                )
                confidence = float(predicted_info.get("confidence", 0.0)) * 100.0
                st.info(
                    f"**Chủ đề dự đoán:** {pred_label} ({confidence:.0f}% độ tin cậy)",
                    icon=":material/label:",
                )
            except Exception:
                st.warning("Chưa thể phân loại chủ đề bài báo lúc này.", icon=":material/warning:")

    if dialog_tts.get("tts_task_id"):
        poll_interval = (
            TTS_POLL_INTERVAL if dialog_tts.get("tts_status") in TTS_ACTIVE_STATES else None
        )

        @st.fragment(run_every=poll_interval)
        def _render_dialog_tts():
            current = st.session_state.get("dialog_tts") or {}
            if current.get("article_key") != article_key or not current.get("tts_task_id"):
                return
            changed, reached_terminal_sync = _sync_tts_state_container(current)
            reached_terminal_ui = _render_streaming_tts_widget(
                current, key_prefix="dlg_tts_q"
            )
            if reached_terminal_sync or reached_terminal_ui or (
                changed and current.get("tts_status") == "failed"
            ):
                st.rerun(scope="fragment")

        _render_dialog_tts()

    if sapo:
        st.info(sapo, icon=":material/format_quote:")
    if body:
        for paragraph in body.split("\n\n"):
            clean_paragraph = paragraph.strip()
            if clean_paragraph:
                st.write(clean_paragraph)
    elif not sapo:
        st.warning("Bài báo chưa có nội dung toàn văn.", icon=":material/warning:")

    try:
        exclude_ids = {article_key} if content.get("article_id") else None
        related_articles = recommend_for_article(
            {**content, "category": cat_slug},
            limit=3,
            exclude_ids=exclude_ids,
        )
    except Exception:
        related_articles = []

    if related_articles:
        st.divider()
        st.markdown("#### Bài viết liên quan")
        for idx, rel in enumerate(related_articles, start=1):
            rel_title = rel.get("title") or "Không có tiêu đề"
            rel_src = SOURCE_DISPLAY.get(rel.get("source") or "", rel.get("source") or "Không rõ nguồn")
            rel_cat = rel.get("category") or ""
            rel_pub = rel.get("published_at_display") or rel.get("published_at") or ""
            rel_meta = [rel_src]
            if rel_cat:
                rel_meta.append(CATEGORY_DISPLAY.get(rel_cat, rel_cat))
            if rel_pub:
                rel_meta.append(rel_pub)

            with st.container(border=True):
                st.markdown(f"**{rel_title}**")
                st.caption("  •  ".join(rel_meta))
                rel_col1, rel_col2 = st.columns(2)
                with rel_col1:
                    if st.button(
                        "Đọc bài",
                        key=f"dlg_rel_read_{article_key}_{idx}",
                        icon=":material/menu_book:",
                        use_container_width=True,
                    ):
                        if dialog_tts.get("tts_task_id") and dialog_tts.get("tts_status") in TTS_ACTIVE_STATES:
                            cancel_tts_task(dialog_tts["tts_task_id"])
                        st.session_state.dialog_tts = None
                        st.session_state.dialog_ui_state = None
                        st.session_state.dialog_article_override = dict(rel)
                        st.rerun(scope="fragment")
                with rel_col2:
                    if st.button(
                        "Ghim hỏi tiếp",
                        key=f"dlg_rel_pin_{article_key}_{idx}",
                        icon=":material/chat_bubble:",
                        use_container_width=True,
                    ):
                        _on_dialog_dismiss()
                        _record_user_interaction(article=rel, weight=2)
                        st.session_state.pinned_article = dict(rel)
                        st.session_state.active_article = dict(rel)
                        st.session_state.conv_state.select(rel, "pin")
                        st.session_state.toast_notice = f"Đã ghim bài: {_short_title(rel_title, 52)}"
                        st.rerun()


# ============================================================
# 3. HIỂN THỊ THẺ BÀI BÁO & TRẠNG THÁI
# ============================================================
def _short_title(title: str, limit: int = 58) -> str:
    clean = " ".join((title or "Bài báo").split())
    return clean if len(clean) <= limit else clean[: limit - 3].rstrip() + "..."


def _render_single_source_card(
    source: dict[str, Any],
    index: int,
    message_key: str,
) -> None:
    title = source.get("title") or "Không có tiêu đề"
    src_slug = source.get("source") or ""
    cat_slug = source.get("category") or ""
    published = source.get("published_at_display") or source.get("published_at") or ""
    url = source.get("url") or ""
    sapo = (source.get("sapo") or "").strip()

    with st.container(border=True):
        st.markdown(f"**{index}. {title}**")

        source_label = SOURCE_DISPLAY.get(src_slug, src_slug or "Không rõ nguồn")
        meta_bits = []
        if cat_slug:
            meta_bits.append(CATEGORY_DISPLAY.get(cat_slug, cat_slug))
        if published:
            meta_bits.append(published)
        meta_text = f"  :gray[{' · '.join(meta_bits)}]" if meta_bits else ""
        st.markdown(f":red-badge[{source_label}]{meta_text}")

        if sapo:
            preview = sapo if len(sapo) <= 200 else sapo[:197].rstrip() + "..."
            st.write(preview)

        # One bordered main action, the rest as quieter text buttons.
        with st.container(horizontal=True, wrap=True, gap="small", vertical_alignment="center"):
            summarize_clicked = st.button(
                "Tóm tắt",
                key=f"sum_{message_key}_{index}",
                icon=":material/auto_awesome:",
                width="content",
            )
            read_clicked = st.button(
                "Đọc bài",
                key=f"read_{message_key}_{index}",
                icon=":material/menu_book:",
                type="tertiary",
                width="content",
            )
            ask_clicked = st.button(
                "Hỏi bài này",
                key=f"pin_{message_key}_{index}",
                icon=":material/chat_bubble:",
                type="tertiary",
                width="content",
            )
            if url.startswith(("https://", "http://")):
                st.link_button(
                    "Bài gốc",
                    url,
                    icon=":material/open_in_new:",
                    type="tertiary",
                    width="content",
                )

        if read_clicked:
            _record_user_interaction(article=source, weight=2)
            st.session_state.dialog_article_override = None
            show_article_dialog(source, mode="read")
        if summarize_clicked:
            _record_user_interaction(article=source, weight=2)
            st.session_state.active_article = source
            queue_user_turn(
                f"Tóm tắt bài số {index}: {_short_title(title)}",
                speak_response=(st.session_state.interaction_mode == MODES[2]),
                target_article=source,
                target_action="summarize",
            )
            st.rerun()
        if ask_clicked:
            _record_user_interaction(article=source, weight=2)
            st.session_state.pinned_article = source
            st.session_state.active_article = source
            st.session_state.conv_state.select(source, "pin")
            st.session_state.toast_notice = (
                f"Đã ghim bài: {_short_title(title, 52)}. Hãy chọn gợi ý bên dưới hoặc nhập câu hỏi."
            )
            st.rerun()


def render_sources(
    sources: list[dict[str, Any]],
    message_key: str,
    *,
    is_latest_source_message: bool = True,
) -> None:
    if not sources:
        return

    is_expanded = (
        is_latest_source_message
        or st.session_state.get("expanded_history_message_id") == message_key
    )
    if not is_expanded:
        with st.expander(
            f"Xem lại {len(sources)} nguồn bài báo từ lượt này",
            icon=":material/library_books:",
        ):
            for idx, source in enumerate(sources, start=1):
                title = source.get("title") or "Không có tiêu đề"
                url = source.get("url") or ""
                src_slug = source.get("source") or ""
                src_label = SOURCE_DISPLAY.get(src_slug, src_slug)
                if url.startswith(("https://", "http://")):
                    st.markdown(f"{idx}. [{title}]({url}) — *{src_label}*")
                else:
                    st.markdown(f"{idx}. **{title}** — *{src_label}*")
            if st.button(
                "Hiện nút thao tác cho danh sách này",
                key=f"expand_hist_{message_key}",
                icon=":material/refresh:",
            ):
                st.session_state.expanded_history_message_id = message_key
                if len(sources) > 1:
                    st.session_state.last_search_sources = sources
                    st.session_state.conv_state.show_list(sources, None)
                else:
                    st.session_state.active_article = sources[0]
                    st.session_state.conv_state.select(sources[0], "open")
                st.rerun()
        return

    st.markdown("#### Nguồn bài báo liên quan")
    primary = sources[:5]
    extra = sources[5:]

    for idx, source in enumerate(primary, start=1):
        _render_single_source_card(source, idx, message_key)

    if extra:
        with st.expander(
            f"Xem thêm {len(extra)} bài báo khác",
            icon=":material/expand_more:",
        ):
            for idx, source in enumerate(extra, start=6):
                _render_single_source_card(source, idx, message_key)


def _get_message_by_id(message_id: str) -> dict[str, Any] | None:
    for msg in st.session_state.messages:
        if msg.get("id") == message_id:
            return msg
    return None


# ============================================================
# 4. TIỆN ÍCH ÂM THANH & XỬ LÝ HỘI THOẠI
# ============================================================
def make_wav_bytes(samples: np.ndarray) -> bytes:
    """Wrap mono int16 PCM samples into a WAV payload."""
    return pcm_to_wav(samples, SAMPLE_RATE)


def _get_voice_vad() -> HandsFreeVAD:
    """Return the session-scoped hands-free voice detector instance."""
    vad = st.session_state.get("voice_vad")
    if not isinstance(vad, HandsFreeVAD):
        vad = HandsFreeVAD()
        st.session_state.voice_vad = vad
    return vad


def reset_voice_buffer() -> None:
    """Reset hands-free speech buffering while keeping ambient calibration."""
    _get_voice_vad().reset_buffer()


def _on_hands_free_mic_toggle() -> None:
    """Remount the WebRTC component when the mic is switched off.

    streamlit-webrtc's stop only closes the connection it is tracking; extra
    connections from its racing restarts keep their microphone tracks live.
    A new component key unmounts the old iframe, which ends every track it
    opened, so the browser really releases the microphone.
    """
    if not st.session_state.get("hands_free_mic_on"):
        st.session_state.voice_webrtc_generation += 1
        st.session_state.voice_remount_hold = False
        st.session_state.voice_not_playing_since = None
        reset_voice_buffer()


def cancel_active_tts() -> None:
    """Stop any running chat or dialog TTS tasks cleanly and reset old message players."""
    for msg in st.session_state.messages:
        if msg.get("role") != "assistant":
            continue
        msg["tts_autoplay"] = False
        task_id = msg.get("tts_task_id")
        if task_id and msg.get("tts_status") in TTS_ACTIVE_STATES:
            cancel_tts_task(task_id)
        for tts_key in (
            "tts_task_id",
            "tts_status",
            "tts_progress",
            "tts_segments",
            "tts_combined_audio",
            "tts_first_segment_at",
            "tts_component_failed",
            "tts_error",
            "tts_warning",
        ):
            msg.pop(tts_key, None)

    dialog_tts = st.session_state.get("dialog_tts")
    if isinstance(dialog_tts, dict):
        dlg_task = dialog_tts.get("tts_task_id")
        if dlg_task and dialog_tts.get("tts_status") in TTS_ACTIVE_STATES:
            cancel_tts_task(dlg_task)
            dialog_tts["tts_status"] = "cancelled"
        _clear_tts_audio_payload(dialog_tts)

    st.session_state.voice_mute_until = 0.0


def queue_user_turn(
    question: str,
    *,
    speak_response: bool = False,
    target_article: dict[str, Any] | None = None,
    target_action: str | None = None,
) -> None:
    """Append the user bubble immediately and schedule live execution on rerun."""
    clean_question = (question or "").strip()
    if not clean_question:
        return

    cancel_active_tts()
    st.session_state.messages.append(
        {
            "id": str(uuid.uuid4()),
            "role": "user",
            "content": clean_question,
        }
    )
    st.session_state.pending_turn = {
        "question": clean_question,
        "speak_response": bool(speak_response),
        "target_article": target_article,
        "target_action": target_action,
    }


_TURN_STATE_KEYS = (
    "conv_state",
    "user_profile",
    "last_search_sources",
    "pinned_article",
    "active_article",
)


def _prepare_pending_turn_attempt(pending: dict[str, Any]) -> None:
    """Make re-running a pending turn safe after a rerun cut the last attempt short.

    `pending_turn` is only cleared once the answer is stored, so any rerun request
    during an answer (a mic reconnect, a click, typing) stops the run and the next
    run executes the turn again. The first attempt saves the state a turn can
    change; later attempts restore it and cancel the abandoned attempt's TTS task,
    so the retry starts from exactly the same state instead of a half-updated one.
    """
    snapshot = pending.get("_state_snapshot")
    if snapshot is None:
        pending["_state_snapshot"] = {
            key: copy.deepcopy(st.session_state.get(key)) for key in _TURN_STATE_KEYS
        }
        return

    print("[TURN] Lượt trước bị ngắt giữa chừng, khôi phục trạng thái và chạy lại:", repr(pending.get("question")))
    for key, value in snapshot.items():
        st.session_state[key] = copy.deepcopy(value)
    stale_task = pending.pop("_tts_task_id", None)
    if stale_task:
        cancel_tts_task(stale_task)


def _execute_pending_turn(pending: dict[str, Any]) -> None:
    """Run one queued turn inside a live assistant bubble in a single pass."""
    question = (pending.get("question") or "").strip()
    speak_response = bool(pending.get("speak_response", False))
    target_article = pending.get("target_article")
    target_action = pending.get("target_action")

    source_filter = SOURCE_LABELS.get(st.session_state.filter_source_label)
    category_filter = CATEGORY_LABELS.get(st.session_state.filter_category_label)
    prior_messages = st.session_state.messages[:-1] if st.session_state.messages else []
    chat_history = _build_chat_history(prior_messages, max_turns=4)

    assistant_message: dict[str, Any] = {
        "id": str(uuid.uuid4()),
        "role": "assistant",
        "content": "",
        "sources": [],
        "intent": "",
        "tts_autoplay": speak_response,
    }

    with st.chat_message("assistant", avatar=CHAT_AVATARS["assistant"]):
        try:
            with st.spinner("Đang tìm kiếm và tổng hợp thông tin..."):
                if target_article is not None:
                    outcome = respond_on_article(
                        question,
                        target_article,
                        str(target_action or "summarize"),
                        st.session_state.conv_state,
                        chat_history=chat_history,
                        user_profile=st.session_state.user_profile,
                    )
                else:
                    outcome = prepare_turn_response(
                        question,
                        source_filter=source_filter,
                        category_filter=category_filter,
                        concise_list=True,
                        state=st.session_state.conv_state,
                        chat_history=chat_history,
                        user_profile=st.session_state.user_profile,
                    )

            if outcome.get("kind") == "qa_stream":
                streamed_text = st.write_stream(outcome["stream"])
                answer = (
                    streamed_text
                    if isinstance(streamed_text, str)
                    else "".join(str(part) for part in streamed_text)
                ).strip() or "Hiện chưa tạo được câu trả lời phù hợp."
            else:
                answer = str(outcome.get("answer") or "Hiện chưa tạo được câu trả lời phù hợp.")
                st.markdown(answer)

            sources = outcome.get("sources") or []
            selected_single = bool(outcome.get("selected_single", False))
            intent_name = outcome.get("intent", "")
        except Exception as error:
            print("Lỗi xử lý yêu cầu:", repr(error))
            answer = "Hiện hệ thống chưa xử lý được yêu cầu này. Bạn vui lòng thử lại sau."
            st.markdown(answer)
            sources = []
            selected_single = False
            intent_name = "error"

        conv_state = st.session_state.conv_state
        st.session_state.last_search_sources = list(conv_state.items)
        st.session_state.pinned_article = conv_state.pinned
        if selected_single and sources:
            st.session_state.active_article = sources[0]
        elif sources:
            st.session_state.active_article = None

        if target_article is None and intent_name == "topic_search" and sources:
            cats = {s.get("category") for s in sources if s.get("category")}
            if len(cats) == 1:
                _record_user_interaction(article={"category": next(iter(cats))}, weight=1)

        assistant_message.update(
            {
                "content": answer,
                "sources": sources,
                "intent": intent_name,
            }
        )

        if speak_response and intent_name != "error":
            speech_text = build_reading_text(answer, sources=sources)
            if speech_text:
                _start_tts_for_container(
                    assistant_message,
                    speech_text,
                    voice=DEFAULT_VOICE,
                )
                # Remembered so a retry can cancel this task if the run is cut short.
                pending["_tts_task_id"] = assistant_message.get("tts_task_id")

        st.session_state.messages.append(assistant_message)
        st.session_state.expanded_history_message_id = None
        st.session_state.pending_turn = None

        _render_message_audio_controls(assistant_message)
        render_sources(
            sources,
            message_key=assistant_message["id"],
            is_latest_source_message=True,
        )


def browse_filtered_news(*, speak_response: bool = False) -> None:
    """Show latest articles matching the sidebar source/category filters."""
    cancel_active_tts()
    src_label = st.session_state.filter_source_label
    cat_label = st.session_state.filter_category_label
    src_slug = SOURCE_LABELS.get(src_label)
    cat_slug = CATEGORY_LABELS.get(cat_label)

    articles, _total_count, dated_count = get_latest_articles(
        limit=BROWSE_NEWS_LIMIT,
        source=src_slug,
        category=cat_slug,
    )
    heading_parts = []
    if cat_slug:
        heading_parts.append(f"chuyên mục **{cat_label}**")
    if src_slug:
        heading_parts.append(f"báo **{src_label}**")
    prompt_label = (
        "Xem tin mới nhất thuộc " + ", ".join(heading_parts)
        if heading_parts
        else f"Xem {BROWSE_NEWS_LIMIT} tin mới nhất hôm nay"
    )

    answer = _format_latest_news(articles, dated_count, concise=True)
    if articles:
        st.session_state.last_search_sources = articles
        st.session_state.active_article = None
        st.session_state.conv_state.show_list(
            articles, ListRequest(action="latest", source=src_slug, category=cat_slug)
        )
        if cat_slug:
            _record_user_interaction(article={"category": cat_slug}, query=cat_label, weight=1)

    st.session_state.messages.append(
        {"id": str(uuid.uuid4()), "role": "user", "content": prompt_label}
    )
    assistant_message: dict[str, Any] = {
        "id": str(uuid.uuid4()),
        "role": "assistant",
        "content": answer,
        "sources": articles,
        "intent": "latest_news",
        "tts_autoplay": speak_response,
    }
    if speak_response:
        speech_text = build_reading_text(answer, sources=articles)
        if speech_text:
            _start_tts_for_container(
                assistant_message,
                speech_text,
                voice=DEFAULT_VOICE,
            )
    st.session_state.messages.append(assistant_message)


def _render_message_audio_controls(message: dict[str, Any]) -> None:
    """Render a compact listen/replay button and an isolated streaming TTS fragment."""
    msg_id = message["id"]
    intent_name = message.get("intent", "")
    tts_status = message.get("tts_status")

    is_tts_active = tts_status in TTS_ACTIVE_STATES
    if intent_name not in {"empty", "error"} and not is_tts_active:
        has_played = tts_status in {"finished", "cancelled", "failed"}
        btn_label = "Nghe lại" if has_played else "Nghe trả lời"
        btn_icon = ":material/replay:" if has_played else ":material/volume_up:"
        if st.button(btn_label, key=f"speak_{msg_id}", icon=btn_icon):
            cancel_active_tts()
            speech_text = build_reading_text(
                message.get("content", ""),
                sources=message.get("sources"),
            )
            if speech_text:
                _start_tts_for_container(
                    message,
                    speech_text,
                    voice=DEFAULT_VOICE,
                )
            st.rerun()

    if not message.get("tts_task_id"):
        return

    poll_interval = TTS_POLL_INTERVAL if tts_status in TTS_ACTIVE_STATES else None

    @st.fragment(run_every=poll_interval)
    def _tts_fragment() -> None:
        current_msg = _get_message_by_id(msg_id)
        if current_msg is None:
            return
        changed, reached_terminal_sync = _sync_tts_state_container(current_msg)
        reached_terminal_ui = _render_streaming_tts_widget(
            current_msg, key_prefix=f"tts_queue_{msg_id}"
        )
        if reached_terminal_sync or reached_terminal_ui:
            st.rerun()
        elif changed and current_msg.get("tts_status") == "failed":
            st.rerun()

    _tts_fragment()


# ============================================================
# 5. KHỞI TẠO SESSION STATE & KIỂM TRA KHO DỮ LIỆU
# ============================================================
state_defaults: dict[str, Any] = {
    "messages": [],
    "last_search_sources": [],
    "active_article": None,
    "pinned_article": None,
    "conv_state": None,
    "user_profile": None,
    "pending_turn": None,
    "expanded_history_message_id": None,
    "toast_notice": None,
    "dialog_tts": None,
    "dialog_article_override": None,
    "dialog_ui_state": None,
    "dialog_last_recorded_id": None,
    "interaction_mode": MODES[0],
    "auto_read_push_to_talk": True,
    "filter_category_label": DEFAULT_CATEGORY_LABEL,
    "filter_source_label": DEFAULT_SOURCE_LABEL,
    "voice_input_version": 0,
    "voice_mute_until": 0.0,
    "voice_vad": None,
    "voice_webrtc_generation": 0,
    "voice_not_playing_since": None,
    "voice_remount_hold": False,
}

for key, value in state_defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value
if st.session_state.conv_state is None:
    st.session_state.conv_state = ConversationState()
if not isinstance(st.session_state.user_profile, UserProfile):
    st.session_state.user_profile = UserProfile()
if not isinstance(st.session_state.voice_vad, HandsFreeVAD):
    st.session_state.voice_vad = HandsFreeVAD()

# ============================================================
# 6. GIAO DIỆN CHÍNH & THANH BÊN
# ============================================================
_today = time.localtime()
st.title("Trợ lý đọc báo thông minh", anchor=False)
st.caption(
    f"{_WEEKDAYS_VI[_today.tm_wday]}, {time.strftime('%d/%m/%Y', _today)}"
    "  ·  Tìm kiếm, tóm tắt và hỏi đáp tin tức từ VnExpress, Tuổi Trẻ và Tiền Phong"
)

try:
    with st.spinner("Đang chuẩn bị dữ liệu tìm kiếm..."):
        initialize_system()
except Exception as error:
    print("Lỗi khởi tạo dữ liệu tin tức:", repr(error))
    st.error(
        "Hiện không thể kết nối tới kho dữ liệu tin tức. Bạn vui lòng thử lại sau.",
        icon=":material/error:",
    )
    st.stop()

if st.session_state.toast_notice:
    st.toast(st.session_state.toast_notice, icon=":material/check_circle:")
    st.session_state.toast_notice = None

with st.sidebar:
    if st.button(
        "Cuộc trò chuyện mới",
        icon=":material/add_comment:",
        type="primary",
        width="stretch",
    ):
        cancel_active_tts()
        st.session_state.messages = []
        st.session_state.last_search_sources = []
        st.session_state.active_article = None
        st.session_state.pinned_article = None
        st.session_state.conv_state = ConversationState()
        st.session_state.pending_turn = None
        st.session_state.expanded_history_message_id = None
        _on_dialog_dismiss()
        reset_voice_buffer()
        st.rerun()

    st.space("small")
    selected_mode = st.radio(
        "Chế độ tương tác",
        options=MODES,
        captions=[
            "Gõ câu hỏi vào khung chat",
            "Ghi âm một câu rồi gửi",
            "Nói tự nhiên, nghe câu trả lời",
        ],
        key="interaction_mode",
    )

    if selected_mode == MODES[1]:
        st.checkbox("Tự động đọc câu trả lời", key="auto_read_push_to_talk")

    # The WebRTC streamer must stay at a fixed position in the element tree:
    # if content above it changes between reruns (chat messages, chips...),
    # the frontend remounts the component and the microphone stream stops.
    voice_ctx = None
    if selected_mode == MODES[2]:
        with st.container(gap="small"):
            hands_free_mic_on = st.toggle(
                ":material/mic: Micro",
                help="Bật micro rồi nói. Hệ thống tự nhận diện khi bạn ngừng nói và đọc câu trả lời.",
                key="hands_free_mic_on",
                on_change=_on_hands_free_mic_toggle,
            )
            # streamlit-webrtc stops the stream on any transient ICE "disconnected"
            # blip. With desired_playing_state=True its frontend restarts the stream
            # whenever it falls back to STOPPED, so the mic stays on until the user
            # turns the toggle off. A restart can still hang (see the watchdog in
            # poll_microphone), which recovers by bumping the key's generation.
            voice_ctx = webrtc_streamer(
                key=f"continuous_voice_chat_{st.session_state.voice_webrtc_generation}",
                mode=WebRtcMode.SENDONLY,
                media_stream_constraints={"video": False, "audio": True},
                audio_receiver_size=1024,
                # After a watchdog remount, mount stopped for one poll tick and
                # then switch on: mounting already "on" starts several racing
                # connections, while an off->on change starts exactly one.
                desired_playing_state=hands_free_mic_on
                and not st.session_state.voice_remount_hold,
                # None lets streamlit-webrtc add Google STUN; an empty list skips it.
                server_rtc_configuration=None if VOICE_SERVER_USE_STUN else {"iceServers": []},
                # The "Micro" toggle above is the only control; hide the component's
                # own mute button so there aren't two mic controls.
                media_toggle_controls=False,
                translations={
                    "start": "Bật micro",
                    "stop": "Tắt micro",
                    "select_device": "Chọn thiết bị",
                },
            )
            # Status line. It must stay below the streamer: anything that appears
            # or disappears above it would move it and restart the microphone.
            if not hands_free_mic_on:
                st.caption("Bật micro rồi nói tự nhiên, không cần bấm gửi.")
            elif voice_ctx.state.playing:
                st.caption(":red[:material/radio_button_checked:] Đang nghe")
            else:
                st.caption(":material/hourglass_top: Đang kết nối micro…")

    st.space("medium")
    st.subheader("Khám phá tin tức", anchor=False)
    st.selectbox(
        "Chuyên mục",
        options=list(CATEGORY_LABELS.keys()),
        key="filter_category_label",
    )
    st.selectbox(
        "Nguồn báo",
        options=list(SOURCE_LABELS.keys()),
        key="filter_source_label",
    )
    if st.button(
        "Xem tin mới",
        icon=":material/newspaper:",
        use_container_width=True,
    ):
        browse_filtered_news(speak_response=(selected_mode == MODES[2]))
        st.rerun()

    filters_active = (
        st.session_state.filter_category_label != DEFAULT_CATEGORY_LABEL
        or st.session_state.filter_source_label != DEFAULT_SOURCE_LABEL
    )
    if filters_active:
        st.button(
            "Đặt lại bộ lọc",
            key="sidebar_reset_filters",
            icon=":material/filter_alt_off:",
            on_click=_reset_filters,
            type="tertiary",
        )

    st.space("medium")
    st.subheader("Gợi ý cho bạn", anchor=False)
    try:
        rec_items, rec_reason = recommend_for_profile(st.session_state.user_profile, limit=3)
    except Exception:
        rec_items, rec_reason = [], ""

    if rec_reason:
        st.caption(rec_reason)
    if rec_items:
        # Keyed so the headline buttons can be left-aligned (see the CSS at the top).
        with st.container(key="sidebar_recs", gap="small"):
            for rec_idx, rec_item in enumerate(rec_items[:3]):
                rec_title = _short_title(rec_item.get("title") or "Bài báo gợi ý", 48)
                rec_key = f"sidebar_rec_{rec_idx}_{rec_item.get('article_id') or rec_idx}"
                if st.button(
                    rec_title,
                    key=rec_key,
                    icon=":material/article:",
                    type="tertiary",
                ):
                    _record_user_interaction(article=rec_item, weight=2)
                    st.session_state.dialog_article_override = None
                    show_article_dialog(rec_item, mode="read")
    else:
        st.caption("Hãy đọc hoặc tìm kiếm vài bài báo để nhận gợi ý phù hợp hơn.")


# Vị trí cố định cho fragment microphone khi dùng chế độ rảnh tay.
voice_fragment_slot = st.container()


# ============================================================
# 7. MÀN HÌNH CHÀO KHI CHƯA CÓ HỘI THOẠI
# ============================================================
if not st.session_state.messages and st.session_state.pending_turn is None:
    st.space("small")
    st.subheader("Hôm nay bạn muốn đọc gì?", anchor=False)
    st.caption("Chọn một gợi ý hoặc chuyên mục, hoặc gõ câu hỏi ở khung bên dưới.")

    starter_prompts = [
        (
            f"{BROWSE_NEWS_LIMIT} tin mới nhất hôm nay",
            "Tin tức mới nhất hôm nay",
            ":material/newspaper:",
        ),
        ("Tin mới nhất về giá vàng", "Tìm bài báo về giá vàng mới nhất", ":material/trending_up:"),
        ("Tóm tắt tin nổi bật về công nghệ", "Tóm tắt bài báo nổi bật về công nghệ", ":material/memory:"),
        ("Gợi ý bài báo đáng đọc hôm nay", "Gợi ý một số bài báo đáng đọc", ":material/recommend:"),
    ]
    with st.container(horizontal=True, wrap=True, gap="small"):
        for idx, (label, prompt, starter_icon) in enumerate(starter_prompts):
            if st.button(
                label,
                key=f"starter_{idx}",
                icon=starter_icon,
                width="content",
            ):
                queue_user_turn(prompt, speak_response=(selected_mode == MODES[2]))
                st.rerun()

    st.space("small")
    st.markdown("#### Duyệt theo chuyên mục")
    cat_buttons = [
        (
            cat_label,
            f"Liệt kê bài báo thuộc chuyên mục {cat_label.lower()}",
            _CATEGORY_ICONS.get(cat_slug, ":material/article:"),
        )
        for cat_slug, cat_label in CATEGORY_DISPLAY.items()
    ]
    with st.container(horizontal=True, wrap=True, gap="small"):
        for cat_title, cat_prompt, cat_icon in cat_buttons:
            if st.button(
                cat_title,
                key=f"quick_cat_{cat_title}",
                icon=cat_icon,
                width="content",
            ):
                queue_user_turn(cat_prompt, speak_response=(selected_mode == MODES[2]))
                st.rerun()


# ============================================================
# 8. LỊCH SỬ HỘI THOẠI & XỬ LÝ LƯỢT ĐANG CHỜ
# ============================================================
latest_source_msg_id: str | None = None
for msg in reversed(st.session_state.messages):
    if msg.get("role") == "assistant" and msg.get("sources"):
        latest_source_msg_id = msg.get("id")
        break

for message in st.session_state.messages:
    if "id" not in message:
        message["id"] = str(uuid.uuid4())

    with st.chat_message(message["role"], avatar=CHAT_AVATARS.get(message["role"])):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            _render_message_audio_controls(message)
            render_sources(
                message.get("sources", []),
                message_key=message["id"],
                is_latest_source_message=(message["id"] == latest_source_msg_id),
            )

if st.session_state.pending_turn is not None:
    _prepare_pending_turn_attempt(st.session_state.pending_turn)
    _execute_pending_turn(st.session_state.pending_turn)


# ============================================================
# 9. BỘ LỌC ĐANG BẬT, BÀI ĐANG GHIM, GỢI Ý NỐI TIẾP & NHẬP LIỆU
# ============================================================
active_filter_parts: list[str] = []
if st.session_state.filter_category_label != DEFAULT_CATEGORY_LABEL:
    active_filter_parts.append(f"Chuyên mục **{st.session_state.filter_category_label}**")
if st.session_state.filter_source_label != DEFAULT_SOURCE_LABEL:
    active_filter_parts.append(f"Báo **{st.session_state.filter_source_label}**")

if active_filter_parts:
    flt_col1, flt_col2 = st.columns([5, 1], vertical_alignment="center")
    with flt_col1:
        st.info(
            "Đang áp dụng bộ lọc: " + " | ".join(active_filter_parts),
            icon=":material/filter_list:",
        )
    with flt_col2:
        st.button(
            "Bỏ lọc",
            key="banner_reset_filters",
            icon=":material/filter_alt_off:",
            on_click=_reset_filters,
            use_container_width=True,
        )

if st.session_state.pinned_article is not None:
    pinned_title = st.session_state.pinned_article.get("title") or "Bài báo đang chọn"
    pin_col1, pin_col2 = st.columns([5, 1], vertical_alignment="center")
    with pin_col1:
        st.info(
            f"Đang hỏi nối tiếp về bài: **{pinned_title}**",
            icon=":material/push_pin:",
        )
    with pin_col2:
        if st.button(
            "Bỏ ghim",
            key="banner_unpin",
            icon=":material/close:",
            use_container_width=True,
        ):
            st.session_state.pinned_article = None
            st.session_state.conv_state.unpin()
            st.rerun()

# Contextual quick follow-up chips right above the input bar.
focus_article = st.session_state.conv_state.current_article()
search_list = st.session_state.last_search_sources
default_speak = selected_mode == MODES[2]

if focus_article is not None:
    focus_title = _short_title(focus_article.get("title") or "bài báo này", 42)
    st.caption(f"Gợi ý hỏi nối tiếp cho: **{focus_title}**")
    has_list_return = len(search_list) > 1
    chip_row = st.container(horizontal=True, wrap=True, gap="small")
    with chip_row:
        if st.button(
            "Tóm tắt bài này",
            key="chip_focus_sum",
            icon=":material/auto_awesome:",
            width="content",
        ):
            _record_user_interaction(article=focus_article, weight=2)
            queue_user_turn(
                "Tóm tắt bài này",
                speak_response=default_speak,
                target_article=focus_article,
                target_action="summarize",
            )
            st.rerun()
    with chip_row:
        if st.button(
            "Đọc toàn văn",
            key="chip_focus_detail",
            icon=":material/menu_book:",
            width="content",
        ):
            _record_user_interaction(article=focus_article, weight=2)
            st.session_state.dialog_article_override = None
            show_article_dialog(focus_article, mode="read")
    with chip_row:
        if st.button(
            "Điểm chính là gì?",
            key="chip_focus_qa",
            icon=":material/help:",
            width="content",
        ):
            _record_user_interaction(article=focus_article, weight=2)
            queue_user_turn(
                "Ý chính và các thông tin quan trọng nhất trong bài này là gì?",
                speak_response=default_speak,
                target_article=focus_article,
                target_action="qa",
            )
            st.rerun()
    with chip_row:
        if st.button(
            "Bài tương tự",
            key="chip_focus_similar",
            icon=":material/recommend:",
            width="content",
        ):
            _record_user_interaction(article=focus_article, weight=1)
            queue_user_turn(
                "Tìm bài viết tương tự bài này",
                speak_response=default_speak,
            )
            st.rerun()
    if has_list_return:
        with chip_row:
            if st.button(
                "Về danh sách",
                key="chip_back_to_list",
                icon=":material/arrow_back:",
                width="content",
            ):
                st.session_state.active_article = None
                st.session_state.pinned_article = None
                st.session_state.conv_state.deselect()
                st.rerun()
elif search_list:
    st.caption("Chọn nhanh bài báo trong danh sách vừa tìm:")
    chip_specs: list[tuple[str, str, dict[str, Any], str, str]] = [
        (
            "Tóm tắt bài 1",
            f"Tóm tắt bài số 1: {_short_title(search_list[0].get('title', ''))}",
            search_list[0],
            "summarize",
            ":material/auto_awesome:",
        ),
    ]
    if len(search_list) >= 2:
        chip_specs.append(
            (
                "Tóm tắt bài 2",
                f"Tóm tắt bài số 2: {_short_title(search_list[1].get('title', ''))}",
                search_list[1],
                "summarize",
                ":material/auto_awesome:",
            )
        )
    if len(search_list) >= 3:
        chip_specs.append(
            (
                "Tóm tắt bài 3",
                f"Tóm tắt bài số 3: {_short_title(search_list[2].get('title', ''))}",
                search_list[2],
                "summarize",
                ":material/auto_awesome:",
            )
        )
    chip_specs.append(
        (
            "Đọc bài 1",
            "",
            search_list[0],
            "dialog",
            ":material/menu_book:",
        )
    )
    chip_row = st.container(horizontal=True, wrap=True, gap="small")
    for idx, (chip_label, chip_prompt, chip_art, chip_action, chip_icon) in enumerate(chip_specs):
        with chip_row:
            if st.button(
                chip_label,
                key=f"chip_list_{idx}",
                icon=chip_icon,
                width="content",
            ):
                _record_user_interaction(article=chip_art, weight=2)
                if chip_action == "dialog":
                    st.session_state.dialog_article_override = None
                    show_article_dialog(chip_art, mode="read")
                else:
                    st.session_state.active_article = chip_art
                    queue_user_turn(
                        chip_prompt,
                        speak_response=default_speak,
                        target_article=chip_art,
                        target_action=chip_action,
                    )
                    st.rerun()

recorded_audio = None
if selected_mode == MODES[1]:
    with st.container(border=True):
        st.markdown(":material/mic: **Nhấn để nói câu hỏi tiếng Việt**")
        recorded_audio = st.audio_input(
            "Ghi âm câu hỏi bằng tiếng Việt",
            key=f"voice_input_{st.session_state.voice_input_version}",
            help="Nhấn biểu tượng micro, nói câu hỏi, rồi nhấn dừng để gửi.",
            label_visibility="collapsed",
        )

typed_question = st.chat_input(
    "Nhập câu hỏi, tên nhân vật, chủ đề hoặc 'tóm tắt bài số 1'...",
    key="main_chat_input",
    # Keep the input disabled while an answer is being generated: a new message
    # mid-answer would cut that answer short and force it to be recomputed.
    submit_mode="disable",
)

if recorded_audio is not None:
    st.session_state.voice_input_version += 1
    if typed_question:
        queue_user_turn(
            typed_question,
            speak_response=bool(st.session_state.auto_read_push_to_talk),
        )
        st.rerun()
    else:
        try:
            with st.spinner("Đang nhận dạng giọng nói tiếng Việt..."):
                recognized = transcribe_audio(recorded_audio.getvalue())
            queue_user_turn(
                recognized,
                speak_response=bool(st.session_state.auto_read_push_to_talk),
            )
            st.rerun()
        except SpeechRecognitionError as exc:
            st.warning(str(exc), icon=":material/warning:")
        except Exception:
            st.error(
                "Không thể nhận dạng bản ghi âm lúc này. Bạn vui lòng thử lại.",
                icon=":material/error:",
            )
elif typed_question:
    queue_user_turn(
        typed_question,
        speak_response=(selected_mode == MODES[2]),
    )
    st.rerun()


# ============================================================
# 10. LUỒNG MICROPHONE LIÊN TỤC (KHI Ở CHẾ ĐỘ RẢNH TAY)
# ============================================================
if selected_mode == MODES[2] and voice_ctx is not None:
    mic_wanted = bool(st.session_state.get("hands_free_mic_on"))
    if not mic_wanted:
        st.session_state.voice_not_playing_since = None
    # Keep polling while the mic is wanted, not only while it plays, so the
    # watchdog below can notice a reconnect that never completes.
    voice_poll_interval = (
        VOICE_POLL_INTERVAL if (mic_wanted or voice_ctx.state.playing) else None
    )

    @st.fragment(run_every=voice_poll_interval)
    def poll_microphone() -> None:
        # Watchdog: streamlit-webrtc can hang on a fast restart (the server keeps
        # the dead worker and never answers the new offer). If the mic is wanted
        # but has not been playing for a while, remount the component under a new
        # key; a fresh mount starts one clean connection.
        if st.session_state.voice_remount_hold:
            # The remounted component has rendered stopped; now turn it on.
            st.session_state.voice_remount_hold = False
            st.rerun()
        if st.session_state.get("hands_free_mic_on") and not voice_ctx.state.playing:
            now = time.monotonic()
            since = st.session_state.voice_not_playing_since
            if since is None:
                st.session_state.voice_not_playing_since = now
            elif now - since >= VOICE_RECONNECT_TIMEOUT_SECONDS:
                st.session_state.voice_not_playing_since = None
                st.session_state.voice_webrtc_generation += 1
                st.session_state.voice_remount_hold = True
                reset_voice_buffer()
                st.rerun()
            return
        st.session_state.voice_not_playing_since = None

        tts_active = any(
            msg.get("role") == "assistant" and msg.get("tts_status") in TTS_ACTIVE_STATES
            for msg in st.session_state.messages
        )
        if tts_active:
            if voice_ctx.state.playing and voice_ctx.audio_receiver is not None:
                try:
                    voice_ctx.audio_receiver.get_frames(timeout=0.01)
                except Exception:
                    pass
            reset_voice_buffer()
            return

        if not voice_ctx.state.playing or voice_ctx.audio_receiver is None:
            return

        try:
            audio_frames = voice_ctx.audio_receiver.get_frames(timeout=0.05)
        except (queue.Empty, Exception):
            return

        if time.monotonic() < st.session_state.voice_mute_until:
            reset_voice_buffer()
            return

        if not audio_frames:
            return

        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        vad = _get_voice_vad()
        completed_wav = None

        for input_frame in audio_frames:
            try:
                output_frames = resampler.resample(input_frame)
            except Exception:
                continue

            for output_frame in output_frames:
                samples = output_frame.to_ndarray().reshape(-1).astype(np.int16)
                completed_pcm = vad.process_frame(samples)
                if completed_pcm is not None:
                    completed_wav = make_wav_bytes(completed_pcm)
                    break

            if completed_wav is not None:
                break

        if completed_wav is None:
            return

        try:
            recognized_text = transcribe_audio(completed_wav).strip()
        except SpeechRecognitionError as exc:
            st.toast(str(exc), icon=":material/warning:")
            return
        except Exception:
            st.toast("Không nhận dạng được giọng nói. Hãy thử lại.", icon=":material/warning:")
            return

        if recognized_text:
            queue_user_turn(recognized_text, speak_response=True)
            st.rerun()

    with voice_fragment_slot:
        poll_microphone()
