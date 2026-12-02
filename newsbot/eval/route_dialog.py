"""The dialog routing set: whole conversations and contrast pairs, harder than single messages.

**Conversations.** A planner walks a plausible path through the actions (a list, then a question
about one of its articles, a narrower filter, a follow-up, a thank-you...), preferring actions used
least so far, so the set stays balanced. The screen evolves with it: after a list turn the next turns
see a real numbered list built from the articles, so a user can point at "bài 2" or at "cái bài về
bão ấy". A persona (``route_set.personas``: dialects, voice typing, broken Telex, code-switching,
a sceptic...) writes all the user turns in one call, and about half the turns carry a challenge
(``route_set.challenges``: self-correction, negated wishes, indirect wishes, ellipsis, a request
buried in a ramble, out-of-scope asks, injected instructions...).

**Contrast pairs.** One message and a minimal edit of it that flips the right action between two
actions easy to confuse (``route_set.contrast``). A router is consistent on a pair only if it gets
both; that tests the boundary, not the topic.

The labeler model labels every turn seeing the earlier turns, without the intended action;
disagreements go first in ``route_dialog_review.csv``. Whole conversations and pairs stay in one
split, by topic article. Progress is saved after every call, so a lost runtime resumes where it was.

    python -m newsbot.cli draft-routeset --dialog [--conversations 160] [--pairs 150]
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import random
from typing import Any

from pydantic import BaseModel, Field

from newsbot.config import Settings, get_settings
from newsbot.eval.route_set import LABELER_PROMPT, REF_ACTIONS, RouteItem, _labeler_schema, assign_splits, write_review_sheet
from newsbot.router import ACTION_GUIDE, LABELS, LIST_ACTIONS, Context

START_ACTIONS = ("search", "latest", "answer", "explain", "recommend", "chat", "classify")
LIST_SIZE = 5

CONVERSATION_PROMPT = """Bạn đóng vai một NGƯỜI DÙNG THẬT đang trò chuyện với một trợ lý đọc báo tiếng Việt \
(tìm tin, trả lời câu hỏi, tóm tắt, giải thích, so sánh, phân loại, gợi ý bài, trò chuyện).
Nhân vật của bạn: {persona}.

Viết đúng {n} tin nhắn của người dùng, theo thứ tự các lượt dưới đây. Mỗi tin nhắn:
- phải khiến một người gán nhãn cẩn thận xếp vào đúng Ý ĐỊNH của lượt đó;
- nối tiếp tự nhiên những gì trợ lý vừa làm hoặc vừa hiện ra (được nhắc tới bài trong danh sách bằng số, \
bằng thứ tự hay bằng nội dung);
- mang giọng của nhân vật, và làm đúng THỬ THÁCH nếu lượt đó có. Ví dụ trong thử thách chỉ minh họa CÁCH NÓI; \
ý định vẫn phải là ý định của lượt đó;
- chỉ nhắc "bài 2", "bài đầu"... khi trợ lý đã hiện danh sách ở lượt trước;
- không chép nguyên tiêu đề, không viết lời của trợ lý.

Chủ đề khởi đầu lấy cảm hứng từ tin: {topic}

CÁC LƯỢT:
{turns}

Chỉ trả về JSON theo schema: "messages" là danh sách {n} tin nhắn theo đúng thứ tự."""

CONTRAST_PROMPT = """Bạn soạn dữ liệu kiểm thử khó cho một trợ lý đọc báo tiếng Việt.
Viết {k} CẶP tin nhắn. Trong mỗi cặp:
- tin "a": người dùng {intent_a}
- tin "b": bản SỬA ÍT NHẤT CÓ THỂ của tin "a" (đổi, thêm hoặc bớt vài từ) sao cho ý định đổi thành: người dùng {intent_b}
Hai tin phải giống nhau nhiều nhất có thể; chỉ chỗ quyết định ý định là khác. Các cặp khác nhau về cách nói.
Màn hình lúc đó: {context}.
Giọng người dùng: {persona}.
Chủ đề lấy cảm hứng từ tin: {topic}
Chỉ trả về JSON theo schema."""

LABELER_DIALOG_EXTRA = """
Đọc cả hội thoại trước đó: tin nhắn cuối có thể nối tiếp, tỉnh lược hoặc nhắc bài trong danh sách bằng nội dung.
Nếu người dùng tự sửa, theo ý cuối cùng. Yêu cầu ngoài phạm vi đọc báo là trò chuyện."""


class DraftedTurns(BaseModel):
    messages: list[str] = Field(default_factory=list)


class Pair(BaseModel):
    a: str = ""
    b: str = ""


class DraftedPairs(BaseModel):
    pairs: list[Pair] = Field(default_factory=list)


# --- planning ----------------------------------------------------------------------------------

def _allowed(has_list: bool, has_open: bool) -> list[str]:
    out = list(START_ACTIONS)
    if has_list or has_open:
        out += ["summarize", "show_article", "similar"]
    if has_list:
        out += ["compare"]
    return sorted(set(out), key=LABELS.index)


def plan_conversation(rng: random.Random, counts: dict[str, int], n_turns: int, challenges: list[str],
                      challenge_rate: float) -> list[dict[str, Any]]:
    """The intended action, screen and challenge of each user turn. ``counts`` is updated."""
    steps: list[dict[str, Any]] = []
    has_list = has_open = False
    last = ""
    for turn in range(1, n_turns + 1):
        narrows = last in LIST_ACTIONS and has_list and rng.random() < 0.15
        if narrows:
            action, kind = last, "narrows_list"
        else:
            options = _allowed(has_list, has_open)
            if turn == 1:
                options = [a for a in options if a in START_ACTIONS]
            options = [a for a in options if a != last] or options     # a new wish each turn
            weights = [1.0 / (1 + counts.get(a, 0)) ** 2 for a in options]
            action = rng.choices(options, weights)[0]
            kind = "conversation"
        challenge = rng.choice(challenges) if challenges and rng.random() < challenge_rate else ""
        steps.append({"turn": turn, "action": action, "kind": kind, "has_list": has_list, "has_open": has_open,
                      "last_action": last, "challenge": challenge})
        counts[action] = counts.get(action, 0) + 1
        if action in LIST_ACTIONS:
            has_list = True
        if action == "show_article":
            has_open = True
        last = action
    return steps


def _article_list(corpus, rng: random.Random, record: dict[str, Any]) -> list[dict[str, Any]]:
    """A numbered list as the assistant would show it: the topic article among others of its category."""
    import numpy as np

    df = corpus.df
    mask = (df["category"] == record["category"]).to_numpy() & (df["id"] != record["article_id"]).to_numpy()
    same = [int(p) for p in np.flatnonzero(mask)]
    picks = rng.sample(same, min(LIST_SIZE - 1, len(same))) if same else []
    cards = [corpus.card(p) for p in picks]
    cards.insert(rng.randrange(len(cards) + 1), {k: v for k, v in record.items() if k != "body"})
    return cards


def _show_list(cards: list[dict[str, Any]]) -> str:
    return "\n".join(f"{i}. {c['title']} ({c['source_label']}, {c.get('published_display', '')[:10]})"
                     for i, c in enumerate(cards, 1))


def _assistant_text(action: str, cards: list[dict[str, Any]] | None) -> str:
    if cards is not None:
        return "Đây là các bài:\n" + _show_list(cards)
    return f"[trợ lý đã {ACTION_GUIDE[action][1]}]"


def _screen(step: dict[str, Any]) -> str:
    return Context(step["has_list"], step["has_open"], step["last_action"]).describe()


# --- drafting ----------------------------------------------------------------------------------

def _partial(settings: Settings, name: str) -> Path:
    return settings.paths.eval / f"route_dialog_{name}.partial.jsonl"


def _load_partial(path: Path) -> dict[str, Any]:
    done: dict[str, Any] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["key"]] = row["value"]
    return done


def _save_partial(path: Path, key: str, value: Any) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


def _clean(message: Any) -> str:
    return " ".join(str(message).split())


def draft_conversations(corpus, settings: Settings, llm, model: str, n: int) -> list[RouteItem]:
    cfg = settings.route_set
    rng = random.Random(cfg.seed + 1)
    personas = cfg.personas or ["người dùng bình thường"]
    low, high = (cfg.turns + [4, 8])[:2]
    counts: dict[str, int] = {}
    positions = list(range(len(corpus)))
    rng.shuffle(positions)
    partial = _partial(settings, "conversations")
    done = _load_partial(partial)
    items: list[RouteItem] = []
    for c in range(n):
        steps = plan_conversation(rng, counts, rng.randint(low, high), cfg.challenges, cfg.challenge_rate)
        record = corpus.record(positions[c % len(positions)])
        persona = personas[c % len(personas)]
        lists = {s["turn"]: _article_list(corpus, rng, record) if s["action"] in LIST_ACTIONS else None for s in steps}
        key = f"c{c}"
        if key not in done:
            lines = []
            for s in steps:
                line = f"Lượt {s['turn']} — ý định: người dùng {ACTION_GUIDE[s['action']][0]}"
                if s["kind"] == "narrows_list":
                    line = (f"Lượt {s['turn']} — ý định: CHỈ thu hẹp hoặc đổi bộ lọc (báo, chuyên mục, thời gian, "
                            f"số lượng) của danh sách vừa xem, hoặc xin thêm bài khác; không nêu chủ đề mới")
                if s["challenge"]:
                    line += f"\n   thử thách: {s['challenge']}"
                line += "\n   → sau đó trợ lý: " + _assistant_text(s["action"], lists[s["turn"]]).replace("\n", "\n      ")
                lines.append(line)
            prompt = CONVERSATION_PROMPT.format(persona=persona, n=len(steps), turns="\n".join(lines),
                                                topic=f"{record['title']} ({record['source_label']}, "
                                                      f"{record['category_label']})")
            try:
                out = llm.structured([{"role": "user", "content": prompt}], DraftedTurns, model=model,
                                     temperature=0.9, max_tokens=1500)
                messages = [_clean(m) for m in out.messages]
            except Exception as exc:
                print("  generator error:", exc)
                messages = []
            _save_partial(partial, key, messages)
            done[key] = messages
        messages = done[key]
        if len(messages) < len(steps):
            steps = steps[: len(messages)]           # a short reply keeps the turns it wrote
        history: list[dict[str, str]] = []
        for s, message in zip(steps, messages):
            if 1 <= len(message) <= 600:
                items.append(RouteItem(
                    id=f"dg{c:04d}t{s['turn']}", message=message, action=s["action"], has_list=s["has_list"],
                    has_open=s["has_open"], last_action=s["last_action"], style=persona, kind=s["kind"],
                    challenge=s["challenge"], group=f"dg{c:04d}", turn=s["turn"], history=list(history),
                    topic=record["title"], article_id=record["article_id"], meta={"generator": model},
                ))
            history += [{"role": "user", "content": message},
                        {"role": "assistant", "content": _assistant_text(s["action"], lists[s["turn"]])}]
        if (c + 1) % 10 == 0:
            print(f"  {c + 1}/{n} conversations, {len(items)} turns", flush=True)
    return items


def draft_pairs(corpus, settings: Settings, llm, model: str, n_pairs: int, per_call: int = 3) -> list[RouteItem]:
    cfg = settings.route_set
    rng = random.Random(cfg.seed + 2)
    pairs = [tuple(p) for p in cfg.contrast if len(p) == 2 and all(a in LABELS for a in p)] or [("summarize", "answer")]
    personas = cfg.personas or ["người dùng bình thường"]
    positions = list(range(len(corpus)))
    rng.shuffle(positions)
    partial = _partial(settings, "pairs")
    done = _load_partial(partial)
    items: list[RouteItem] = []
    calls = -(-n_pairs // per_call)
    for k in range(calls):
        a, b = pairs[k % len(pairs)]
        if rng.random() < 0.5:
            a, b = b, a
        record = corpus.record(positions[(k + 7919) % len(positions)])
        needs_list = a in REF_ACTIONS or b in REF_ACTIONS
        cards = _article_list(corpus, rng, record) if needs_list else None
        ctx = Context(needs_list, False, rng.choice(["search", "latest", "recommend"]) if needs_list else "")
        context = ctx.describe() + (". Danh sách đang hiện:\n" + _show_list(cards) if cards else "")
        persona = personas[k % len(personas)]
        key = f"p{k}"
        if key not in done:
            prompt = CONTRAST_PROMPT.format(k=per_call, intent_a=ACTION_GUIDE[a][0], intent_b=ACTION_GUIDE[b][0],
                                            context=context, persona=persona,
                                            topic=f"{record['title']} ({record['source_label']})")
            try:
                out = llm.structured([{"role": "user", "content": prompt}], DraftedPairs, model=model,
                                     temperature=0.9, max_tokens=900)
                value = [[_clean(p.a), _clean(p.b)] for p in out.pairs]
            except Exception as exc:
                print("  generator error:", exc)
                value = []
            _save_partial(partial, key, value)
            done[key] = value
        for j, (text_a, text_b) in enumerate(done[key][:per_call]):
            if not text_a or not text_b or text_a.casefold() == text_b.casefold():
                continue
            group = f"ct{k:04d}{j}"
            history = [{"role": "assistant", "content": "Đây là các bài:\n" + _show_list(cards)}] if cards else []
            for side, text, action in (("a", text_a, a), ("b", text_b, b)):
                items.append(RouteItem(
                    id=f"{group}{side}", message=text, action=action, has_list=ctx.has_list, has_open=False,
                    last_action=ctx.last_action, style=persona, kind="contrast", group=group,
                    challenge=f"{a} ↔ {b}", history=history, topic=record["title"],
                    article_id=record["article_id"], meta={"generator": model},
                ))
        if (k + 1) % 10 == 0:
            print(f"  {k + 1}/{calls} contrast calls, {len(items) // 2} pairs", flush=True)
    return items


def label(items: list[RouteItem], settings: Settings, llm, model: str) -> None:
    """The labeler's action for every item, seeing earlier turns but not the intended action."""
    schema = _labeler_schema()
    options = "\n".join(f"- {name}: {ACTION_GUIDE[name][0]}" for name in LABELS)
    system = LABELER_PROMPT.format(options=options) + LABELER_DIALOG_EXTRA
    partial = _partial(settings, "labels")
    done = _load_partial(partial)
    for n, item in enumerate(items, 1):
        if item.id not in done:
            convo = "\n".join(f"{'Người dùng' if t['role'] == 'user' else 'Trợ lý'}: {t['content'][:600]}"
                              for t in item.history[-8:])
            user = ((f"Hội thoại trước đó:\n{convo}\n\n" if convo else "")
                    + f"Bối cảnh: {item.context.describe()}.\nTin nhắn cuối: \"{item.message}\"")
            try:
                out = llm.structured([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                     schema, model=model, temperature=0.0, max_tokens=250)
                value = out.action
            except Exception as exc:
                print("  labeler error:", exc)
                value = ""
            _save_partial(partial, item.id, value)
            done[item.id] = value
        item.labeler_action = done[item.id]
        item.agree = item.labeler_action == item.action
        if n % 100 == 0:
            print(f"  labeled {n}/{len(items)}", flush=True)


def dedupe_pairs(items: list[RouteItem], settings: Settings, embedder=None) -> list[RouteItem]:
    """Drop a contrast pair when either message repeats an earlier pair's message."""
    import numpy as np

    if not items:
        return []
    if embedder is None:
        from newsbot.models import get_embedder

        embedder = get_embedder()
    vectors = np.asarray(embedder.encode_queries([i.message for i in items]), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9
    groups: dict[str, list[int]] = {}
    for i, item in enumerate(items):
        groups.setdefault(item.group, []).append(i)
    kept: list[int] = []
    for idx in groups.values():
        if kept and any(float(np.max(vectors[kept] @ vectors[i])) >= settings.route_set.near_duplicate for i in idx):
            continue
        kept += idx
    return [items[i] for i in sorted(kept)]


def draft(corpus, settings: Settings | None = None, *, conversations: int | None = None,
          pairs: int | None = None) -> Path:
    from newsbot.llm import get_llm
    from newsbot.runtime import unload_ollama_models

    settings = settings or get_settings()
    cfg = settings.route_set
    llm = get_llm()
    generator = settings.model_for(cfg.generator_model)
    labeler = settings.model_for(cfg.labeler_model)
    out_dir = settings.paths.eval
    out_dir.mkdir(parents=True, exist_ok=True)
    n_conv = cfg.conversations if conversations is None else conversations
    n_pairs = cfg.contrast_pairs if pairs is None else pairs

    items = draft_conversations(corpus, settings, llm, generator, n_conv)
    items += dedupe_pairs(draft_pairs(corpus, settings, llm, generator, n_pairs), settings)
    unload_ollama_models()
    label(items, settings, llm, labeler)
    unload_ollama_models()

    assign_splits(items, cfg.test_fraction, cfg.seed)
    path = out_dir / cfg.dialog_draft_file
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
    write_review_sheet(items, out_dir / cfg.dialog_review_file)
    convs = [i for i in items if i.kind != "contrast"]
    stats = {
        "items": len(items), "generator": generator, "labeler": labeler,
        "conversations": len({i.group for i in convs}), "conversation_turns": len(convs),
        "contrast_pairs": len({i.group for i in items if i.kind == "contrast"}),
        "agreement": round(sum(i.agree for i in items) / max(len(items), 1), 3),
        "agreement_by_kind": {k: round(sum(i.agree for i in items if i.kind == k) / max(1, sum(i.kind == k for i in items)), 3)
                              for k in sorted({i.kind for i in items})},
        "with_challenge": sum(bool(i.challenge) for i in convs),
        "actions": {a: sum(i.action == a for i in items) for a in LABELS},
        "test_items": sum(i.split == "test" for i in items),
    }
    (out_dir / "route_dialog_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in ("conversations", "pairs", "labels"):
        _partial(settings, name).unlink(missing_ok=True)
    print(f"Dialog set: {stats['conversations']} conversations ({len(convs)} turns), {stats['contrast_pairs']} "
          f"contrast pairs; labeler agrees on {stats['agreement']:.0%}. Review: {out_dir / cfg.dialog_review_file}")
    return path
