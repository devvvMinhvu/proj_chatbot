"""Streamlit chat UI for the news assistant (local or on Colab via its port proxy).

    streamlit run app.py
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import streamlit as st

from newsbot.config import get_settings
from newsbot.corpus import Filters

SETTINGS = get_settings()
MODES = ("Văn bản", "Nhấn để nói")
WEEKDAYS = ("Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật")

st.set_page_config(page_title=SETTINGS.ui.title, page_icon=":material/newspaper:", layout="centered")


@st.cache_resource(show_spinner="Đang nạp dữ liệu và mô hình...")
def load_assistant():
    from newsbot.assistant import Assistant
    from newsbot.runtime import start_ollama

    if SETTINGS.llm.backend == "ollama":
        start_ollama(install=False)
    return Assistant(SETTINGS)


def session() -> dict[str, Any]:
    from newsbot.assistant import State

    if "chat" not in st.session_state:
        st.session_state.chat = {"state": State(), "messages": []}
    return st.session_state.chat


def short(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# --- speech ----------------------------------------------------------------------

def speech_audio(text: str, articles: list[dict[str, Any]] | None = None) -> bytes | None:
    """WAV audio of a spoken version of the reply (Piper TTS, runs on CPU)."""
    from voice.reading_text import build_reading_text
    from voice.text_to_speech import _run_async, text_to_speech

    script = build_reading_text(text, sources=articles)
    if not script:
        return None
    try:
        return _run_async(text_to_speech(script))
    except Exception as exc:
        st.toast(f"Không đọc được câu trả lời ({exc}).", icon=":material/volume_off:")
        return None


# --- article views ------------------------------------------------------------------

@st.dialog("Chi tiết bài báo", width="large")
def article_dialog(article_id: str) -> None:
    bot, chat = load_assistant(), session()
    record = bot.corpus.get(article_id)
    if record is None:
        st.warning("Không tìm thấy bài báo.")
        return
    chat["state"].profile.add(article_id, 2.0)
    st.subheader(record["title"])
    st.caption("  ·  ".join(x for x in (record["source_label"], record["category_label"], record["published_display"]) if x))
    cols = st.columns(3)
    summary = cols[0].button("Tóm tắt", icon=":material/auto_awesome:", use_container_width=True)
    topic = cols[1].button("Phân loại", icon=":material/label:", use_container_width=True)
    if record["url"].startswith("http"):
        cols[2].link_button("Bài gốc", record["url"], icon=":material/open_in_new:", use_container_width=True)
    if summary:
        from newsbot.summarize import stream_summary

        with st.container(border=True):
            st.write_stream(stream_summary(record["title"], record["body"] or record["sapo"]))
    if topic:
        from newsbot.classify import predict_text, predict_vector

        pos = bot.corpus.position(article_id)
        result = predict_vector(bot.index.article_vectors[pos]) or predict_text(record["title"] + "\n" + record["body"][:3000], bot.corpus.categories())
        conf = f" ({result['confidence'] * 100:.0f}%)" if result.get("confidence") is not None else ""
        st.info(f"Chủ đề dự đoán: **{result['category_label']}**{conf}", icon=":material/label:")
    if record["sapo"]:
        st.info(record["sapo"], icon=":material/format_quote:")
    for paragraph in (record["body"] or "").split("\n\n"):
        if paragraph.strip():
            st.write(paragraph.strip())
    related = bot.recommender.similar(article_id, 3)
    if related:
        st.divider()
        st.markdown("#### Bài viết tương tự")
        for item in related:
            st.markdown(f"- **{item['title']}** — {item['source_label']} {item['published_display']}")


def render_cards(articles: list[dict[str, Any]], key: str, *, numbered: bool = True) -> None:
    for n, article in enumerate(articles, 1):
        with st.container(border=True):
            st.markdown(f"**{n}. {article['title']}**" if numbered else f"**{article['title']}**")
            meta = " · ".join(x for x in (article.get("category_label"), article.get("published_display")) if x)
            st.markdown(f":red-badge[{article.get('source_label', '')}]  :gray[{meta}]")
            if article.get("sapo"):
                st.write(short(article["sapo"], SETTINGS.ui.card_preview_chars))
            with st.container(horizontal=True, gap="small"):
                if st.button("Tóm tắt", key=f"sum-{key}-{n}", icon=":material/auto_awesome:"):
                    queue_action("summarize", refs=[n], label=f"Tóm tắt bài số {n}: {short(article['title'], 60)}")
                if st.button("Đọc bài", key=f"read-{key}-{n}", icon=":material/menu_book:", type="tertiary"):
                    article_dialog(article["article_id"])
                if st.button("Hỏi bài này", key=f"ask-{key}-{n}", icon=":material/chat_bubble:", type="tertiary"):
                    state = session()["state"]
                    state.open_article = article["article_id"]
                    state.profile.add(article["article_id"], 1.0)
                    st.toast(f"Đang hỏi về: {short(article['title'], 60)}")
                    st.rerun()
                if article.get("url", "").startswith("http"):
                    st.link_button("Bài gốc", article["url"], icon=":material/open_in_new:", type="tertiary")


def render_followups(message: dict[str, Any]) -> None:
    questions = message.get("followups") or []
    if not questions:
        return
    with st.container(horizontal=True, wrap=True, gap="small"):
        for n, question in enumerate(questions):
            if st.button(question, key=f"fu-{message['id']}-{n}", icon=":material/subdirectory_arrow_right:",
                         type="secondary"):
                queue_message(question, st.session_state.get("auto_read", False))


def render_message(message: dict[str, Any], latest: bool) -> None:
    with st.chat_message(message["role"], avatar=":material/person:" if message["role"] == "user" else ":material/auto_stories:"):
        if message.get("text"):
            st.markdown(message["text"])
        if message.get("audio"):
            st.audio(message["audio"], format="audio/wav", autoplay=not message.get("played"))
            message["played"] = True
        articles = message.get("articles") or []
        if message.get("kind") == "article" and articles:
            st.markdown(f"Đã mở bài **{articles[0]['title']}**.")
            if st.button("Xem toàn văn", key=f"open-{message['id']}", icon=":material/menu_book:"):
                article_dialog(articles[0]["article_id"])
        elif articles:
            if latest:
                render_cards(articles, message["id"], numbered=message.get("kind") == "list")
            else:
                with st.expander(f"{len(articles)} bài báo", icon=":material/library_books:"):
                    for n, a in enumerate(articles, 1):
                        st.markdown(f"{n}. [{a['title']}]({a['url']}) — *{a.get('source_label', '')}*")


# --- turns ------------------------------------------------------------------------------

def queue_message(text: str, speak_reply: bool = False) -> None:
    st.session_state.pending = {"text": text, "speak": speak_reply}
    st.rerun()


def queue_action(action: str, *, refs: list[int] | None = None, label: str = "") -> None:
    st.session_state.pending = {"text": label or action, "action": action, "refs": refs or [],
                                "speak": st.session_state.get("auto_read", False)}
    st.rerun()


def run_pending() -> None:
    pending = st.session_state.pop("pending", None)
    if not pending:
        return
    bot, chat = load_assistant(), session()
    state = chat["state"]
    chat["messages"].append({"id": str(uuid.uuid4()), "role": "user", "text": pending["text"]})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(pending["text"])
    message = {"id": str(uuid.uuid4()), "role": "assistant", "text": "", "articles": []}
    with st.chat_message("assistant", avatar=":material/auto_stories:"):
        try:
            with st.spinner("Đang xử lý..."):
                if pending.get("action"):
                    reply = bot.run_action(pending["action"], state, refs=pending.get("refs"))
                else:
                    reply = bot.respond(pending["text"], state)
            text = st.write_stream(reply.chunks()) if reply.stream is not None else reply.text
            if reply.stream is None and text:
                st.markdown(text)
            reply.text = text if isinstance(text, str) else "".join(map(str, text))
            bot.finish(pending["text"], reply, state)
            message.update(text=reply.text, articles=reply.articles, kind=reply.kind)
            if SETTINGS.chat.followups:
                message["followups"] = bot.followups(pending["text"], reply, state)
            if reply.kind == "article" and reply.articles:
                article_dialog(reply.articles[0]["article_id"])
        except Exception as exc:
            message["text"] = f"Hiện chưa xử lý được yêu cầu này ({type(exc).__name__}: {exc})."
            st.error(message["text"])
        if pending.get("speak") and message["text"]:
            with st.spinner("Đang tạo giọng đọc..."):
                message["audio"] = speech_audio(message["text"], message["articles"])
    chat["messages"].append(message)
    st.rerun()


# --- page -------------------------------------------------------------------------------

try:
    bot = load_assistant()
except FileNotFoundError as exc:
    st.error(str(exc), icon=":material/error:")
    st.stop()

chat = session()
state = chat["state"]
today = time.localtime()
st.title(SETTINGS.ui.title, anchor=False)
st.caption(f"{WEEKDAYS[today.tm_wday]}, {time.strftime('%d/%m/%Y', today)} · "
           f"{len(bot.corpus):,} bài từ {', '.join(SETTINGS.data.source_label(s) for s in bot.corpus.sources())}")

with st.sidebar:
    if st.button("Cuộc trò chuyện mới", icon=":material/add_comment:", type="primary", width="stretch"):
        st.session_state.pop("chat", None)
        st.rerun()
    mode = st.radio("Chế độ", MODES, captions=["Gõ câu hỏi", "Ghi âm một câu rồi gửi"])
    st.checkbox("Đọc to câu trả lời", key="auto_read", value=False)

    st.subheader("Khám phá tin tức", anchor=False)
    category = st.selectbox("Chuyên mục", [None, *bot.corpus.categories()],
                            format_func=lambda c: "Tất cả chuyên mục" if c is None else SETTINGS.data.category_label(c))
    source = st.selectbox("Nguồn báo", [None, *bot.corpus.sources()],
                          format_func=lambda s: "Tất cả báo" if s is None else SETTINGS.data.source_label(s))
    if st.button("Xem tin mới", icon=":material/newspaper:", use_container_width=True):
        filters = Filters(sources=(source,) if source else (), categories=(category,) if category else ())
        articles = bot.corpus.latest(filters, SETTINGS.ui.list_size)
        bot.show_list(articles, state)
        label = " · ".join(x for x in (SETTINGS.data.category_label(category) if category else "",
                                       SETTINGS.data.source_label(source) if source else "") if x)
        chat["messages"] += [
            {"id": str(uuid.uuid4()), "role": "user", "text": f"Tin mới nhất {label}".strip()},
            {"id": str(uuid.uuid4()), "role": "assistant", "text": f"{len(articles)} tin mới nhất.", "articles": articles, "kind": "list"},
        ]
        st.rerun()

    st.subheader("Gợi ý cho bạn", anchor=False)
    recs, caption = bot.recommender.for_profile(state.profile, 3)
    st.caption(caption)
    for item in recs:
        if st.button(short(item["title"], 60), key=f"rec-{item['article_id']}", icon=":material/article:", type="tertiary"):
            article_dialog(item["article_id"])

if not chat["messages"] and "pending" not in st.session_state:
    st.subheader("Hôm nay bạn muốn đọc gì?", anchor=False)
    starters = ["Hôm nay có tin gì đáng chú ý?", "Giá vàng gần đây biến động thế nào?",
                "Giải thích vì sao lãi suất ảnh hưởng tới giá vàng", "Tóm tắt tin công nghệ nổi bật",
                "Gợi ý vài bài đáng đọc"]
    with st.container(horizontal=True, wrap=True, gap="small"):
        for n, prompt in enumerate(starters):
            if st.button(prompt, key=f"starter-{n}"):
                queue_message(prompt, st.session_state.get("auto_read", False))

latest_with_articles = max((i for i, m in enumerate(chat["messages"]) if m.get("articles")), default=-1)
for i, message in enumerate(chat["messages"]):
    render_message(message, latest=i == latest_with_articles)
if chat["messages"] and chat["messages"][-1]["role"] == "assistant" and "pending" not in st.session_state:
    render_followups(chat["messages"][-1])

run_pending()

if state.open_article and bot.corpus.get(state.open_article):
    col1, col2 = st.columns([5, 1], vertical_alignment="center")
    col1.info(f"Đang hỏi về: **{bot.corpus.get(state.open_article)['title']}**", icon=":material/push_pin:")
    if col2.button("Bỏ chọn", icon=":material/close:"):
        state.open_article = None
        st.rerun()

if mode == MODES[1]:
    audio = st.audio_input("Ghi âm câu hỏi", key=f"mic-{len(chat['messages'])}")
    if audio is not None:
        from voice.speech_to_text import SpeechRecognitionError, transcribe_audio

        try:
            queue_message(transcribe_audio(audio.getvalue(), language=SETTINGS.voice.stt_language), True)
        except SpeechRecognitionError as exc:
            st.warning(str(exc))

if prompt := st.chat_input("Trò chuyện, hỏi tin tức, nhờ giải thích hoặc 'tóm tắt bài số 1'..."):
    queue_message(prompt, st.session_state.get("auto_read", False))
