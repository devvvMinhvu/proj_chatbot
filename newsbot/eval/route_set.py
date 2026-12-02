"""The routing set: example messages labeled with the action the assistant should take.

1. ``draft``: for each item an action, a screen context (a numbered list? an open article? the
   previous request) and a writing style are chosen, and a topic is taken from a random article of
   the current data. The generator model (``route_set.generator_model``) writes a few messages a
   user might send. Styles rotate on purpose (no diacritics, texting abbreviations, typos, very
   short, long...), since generated sets mostly fail by being too uniform. A share of items only
   narrow the previous list ("chỉ lấy báo Tuổi Trẻ thôi"), labeled with the previous action.
2. The labeler model (``route_set.labeler_model``, another model family) labels every message
   without seeing the intended action. Disagreements are flagged for the team to check first.
3. Near-duplicates are dropped (embedding cosine), and items are split by topic: test topics never
   appear in training, so the test score says how the router does on news it has not seen.
4. ``route_review.csv``: the team sets ``verified`` (1/0) and may fill ``corrected_action``.
   Optional real messages go in ``route_real.csv`` (columns: message, action, and optionally
   has_list, has_open, last_action); they are always test items.

The chat model (``llm.model``) never writes or labels: it is what the set evaluates.

    python -m newsbot.cli draft-routeset --n 400
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import random
from typing import Any, Literal

from pydantic import BaseModel, Field, create_model

from newsbot.config import Settings, get_settings
from newsbot.router import ACTION_GUIDE, LABELS, LIST_ACTIONS, Context

REVIEW_COLUMNS = [
    "id", "verified", "message", "action", "labeler_action", "agree", "corrected_action", "notes",
    "has_list", "has_open", "last_action", "style", "kind", "challenge", "group", "turn", "earlier_turns",
    "topic", "split",
]

GENERATOR_PROMPT = """Bạn soạn dữ liệu kiểm thử cho một trợ lý đọc báo tiếng Việt (chatbot tìm tin, trả lời câu hỏi, \
tóm tắt, giải thích, so sánh, phân loại, gợi ý bài, trò chuyện).
Viết {n} tin nhắn KHÁC NHAU mà người dùng thật có thể gõ, sao cho người gán nhãn cẩn thận sẽ xếp vào yêu cầu: \
{intent}

Yêu cầu:
- Màn hình lúc đó: {context}.
- Phong cách viết: {style}.
- Đa dạng cách nói: không lặp cấu trúc, không lần nào cũng dùng cùng một động từ; có câu hỏi, câu ra lệnh, câu cụt.
- Chủ đề lấy cảm hứng từ tin dưới đây, nhưng diễn đạt lại bằng lời người dùng, KHÔNG chép nguyên tiêu đề.
{extra}
Chỉ trả về JSON theo schema."""

NARROW_EXTRA = ("- Đây là tin nhắn tiếp theo, CHỈ thu hẹp hoặc đổi bộ lọc của danh sách vừa xem (theo báo, chuyên mục, "
                "thời gian, số lượng) hoặc xin xem thêm bài khác; KHÔNG nêu chủ đề mới.")
REF_EXTRA = ("- Nhắc tới bài trong danh sách bằng số thứ tự (bài 2, bài đầu, bài cuối, bài 1 và 3...) hoặc bài đang mở "
             "(bài này, bài vừa đọc) cho phù hợp.")

LABELER_PROMPT = """Bạn gán nhãn tin nhắn người dùng gửi cho một trợ lý đọc báo tiếng Việt. Chọn hành động trợ lý nên làm:
{options}
Nếu tin nhắn chỉ thu hẹp/đổi bộ lọc hoặc xin thêm bài của danh sách vừa xem, chọn đúng hành động của yêu cầu trước.
Viết lý do ngắn trước, rồi chọn action."""

REF_ACTIONS = ("summarize", "show_article", "compare", "classify", "similar")


class Drafted(BaseModel):
    messages: list[str] = Field(default_factory=list)


@dataclass
class RouteItem:
    id: str
    message: str
    action: str
    has_list: bool = False
    has_open: bool = False
    last_action: str = ""
    style: str = ""
    kind: str = "request"            # request | refers_to_list | narrows_list | conversation | contrast | real
    topic: str = ""
    article_id: str = ""
    split: str = "train"
    labeler_action: str = ""
    agree: bool = True
    verified: int | None = None
    notes: str = ""
    challenge: str = ""              # dialog set: the difficulty the writer was asked to put in
    group: str = ""                  # dialog set: conversation id, or contrast pair id
    turn: int = 0                    # dialog set: user turn number in its conversation (1-based)
    history: list[dict[str, str]] = field(default_factory=list)  # earlier turns, user and assistant
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def context(self) -> Context:
        return Context(self.has_list, self.has_open, self.last_action)


def _plan_items(corpus, n_calls: int, settings: Settings) -> list[dict[str, Any]]:
    """One generator call each: intended action, context, style, topic article."""
    cfg = settings.route_set
    rng = random.Random(cfg.seed)
    styles = cfg.styles or ["tiếng Việt chuẩn"]
    positions = list(range(len(corpus)))
    rng.shuffle(positions)
    plans = []
    for k in range(n_calls):
        pos = positions[k % len(positions)]
        roll = rng.random()
        if roll < 0.1:                                   # narrows the previous list
            action, kind = rng.choice(LIST_ACTIONS[:2] + ("recommend",)), "narrows_list"
            has_list, has_open, last = True, False, action
        else:
            action = LABELS[k % len(LABELS)]
            kind = "request"
            has_list = rng.random() < (0.85 if action in REF_ACTIONS else 0.35)
            has_open = rng.random() < (0.3 if action in REF_ACTIONS else 0.15)
            last = rng.choice(["", "", "search", "latest", "answer", "summarize", "chat"]) if has_list or has_open else ""
            if action in REF_ACTIONS and (has_list or has_open):
                kind = "refers_to_list"
        plans.append({"action": action, "kind": kind, "has_list": has_list, "has_open": has_open,
                      "last_action": last, "style": styles[k % len(styles)], "article_pos": pos})
    return plans


def _labeler_schema():
    return create_model("Label", reason=(str, ""), action=(Literal[tuple(LABELS)], ...))


def draft(corpus, n: int | None = None, settings: Settings | None = None) -> Path:
    from newsbot.llm import get_llm
    from newsbot.runtime import unload_ollama_models

    settings = settings or get_settings()
    cfg = settings.route_set
    n = n or cfg.n_items
    llm = get_llm()
    generator = settings.model_for(cfg.generator_model)
    labeler = settings.model_for(cfg.labeler_model)
    if settings.llm.model in (generator, labeler):
        print(f"Warning: the chat model {settings.llm.model} writes or labels its own test set.")
    plans = _plan_items(corpus, int(n / max(cfg.per_call, 1) * 1.5) + len(LABELS), settings)

    # 1. write (generator only, so one model stays loaded)
    drafted: list[RouteItem] = []
    for k, plan in enumerate(plans):
        if len(drafted) >= n * 1.4:
            break
        record = corpus.record(plan["article_pos"])
        ctx = Context(plan["has_list"], plan["has_open"], plan["last_action"])
        extra = NARROW_EXTRA if plan["kind"] == "narrows_list" else REF_EXTRA if plan["kind"] == "refers_to_list" else ""
        prompt = GENERATOR_PROMPT.format(n=cfg.per_call, intent=ACTION_GUIDE[plan["action"]][0],
                                         context=ctx.describe(), style=plan["style"], extra=extra)
        user = (f"Tin tham khảo: {record['title']}\n{record['sapo'][:300]}\n"
                f"(báo {record['source_label']}, chuyên mục {record['category_label']})")
        try:
            out = llm.structured([{"role": "system", "content": prompt}, {"role": "user", "content": user}],
                                 Drafted, model=generator, temperature=0.9, max_tokens=600)
        except Exception as exc:
            print("  generator error:", exc)
            continue
        for message in out.messages[: cfg.per_call]:
            message = " ".join(str(message).split())
            if 2 <= len(message) <= 400:
                drafted.append(RouteItem(
                    id="", message=message, action=plan["action"], has_list=plan["has_list"], has_open=plan["has_open"],
                    last_action=plan["last_action"], style=plan["style"], kind=plan["kind"], topic=record["title"],
                    article_id=record["article_id"], meta={"generator": generator},
                ))
        if (k + 1) % 20 == 0:
            print(f"  {k + 1} generator calls, {len(drafted)} messages", flush=True)

    # 2. label independently (labeler only)
    unload_ollama_models()
    schema = _labeler_schema()
    options = "\n".join(f"- {label}: {ACTION_GUIDE[label][0]}" for label in LABELS)
    for item in drafted:
        user = f"Bối cảnh: {item.context.describe()}.\nTin nhắn: \"{item.message}\""
        try:
            label = llm.structured([{"role": "system", "content": LABELER_PROMPT.format(options=options)},
                                    {"role": "user", "content": user}], schema, model=labeler, temperature=0.0,
                                   max_tokens=200)
            item.labeler_action = label.action
        except Exception as exc:
            print("  labeler error:", exc)
            item.labeler_action = ""
        item.agree = item.labeler_action == item.action
    unload_ollama_models()

    # 3. drop near-duplicates, cap, split by topic
    kept = dedupe(drafted, settings)[:n]
    assign_splits(kept, cfg.test_fraction, cfg.seed)
    for number, item in enumerate(kept, 1):
        item.id = f"rt{number:04d}"
    out_dir = settings.paths.eval
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / cfg.draft_file
    with path.open("w", encoding="utf-8") as handle:
        for item in kept:
            handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
    write_review_sheet(kept, out_dir / cfg.review_file)
    stats = {
        "kept": len(kept), "drafted": len(drafted), "generator": generator, "labeler": labeler,
        "agreement": round(sum(i.agree for i in kept) / max(len(kept), 1), 3),
        "actions": {a: sum(i.action == a for i in kept) for a in LABELS},
        "kinds": {k: sum(i.kind == k for i in kept) for k in sorted({i.kind for i in kept})},
        "test_items": sum(i.split == "test" for i in kept),
    }
    (out_dir / "route_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Kept {len(kept)} messages (labeler agrees on {stats['agreement']:.0%}). Review: {out_dir / cfg.review_file}")
    return path


def dedupe(items: list[RouteItem], settings: Settings, embedder=None) -> list[RouteItem]:
    """Drop messages whose embedding is too close to an earlier one."""
    import numpy as np

    if not items:
        return []
    if embedder is None:
        from newsbot.models import get_embedder

        embedder = get_embedder()
    vectors = np.asarray(embedder.encode_queries([i.message for i in items]), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9
    kept_idx: list[int] = []
    for i in range(len(items)):
        if kept_idx and float(np.max(vectors[kept_idx] @ vectors[i])) >= settings.route_set.near_duplicate:
            continue
        kept_idx.append(i)
    # interleave actions so a cap keeps the balance
    by_action: dict[str, list[RouteItem]] = {}
    for i in kept_idx:
        by_action.setdefault(items[i].action, []).append(items[i])
    out: list[RouteItem] = []
    while any(by_action.values()):
        for action in list(by_action):
            if by_action[action]:
                out.append(by_action[action].pop(0))
    return out


def assign_splits(items: list[RouteItem], test_fraction: float, seed: int) -> None:
    """Whole topics go to test, so no test message shares a topic article with training."""
    topics = sorted({i.article_id or i.topic for i in items})
    random.Random(seed).shuffle(topics)
    test = set(topics[: round(len(topics) * test_fraction)])
    for item in items:
        item.split = "test" if (item.article_id or item.topic) in test else "train"


def write_review_sheet(items: list[RouteItem], path: Path) -> None:
    existing = _read_csv(path) if path.exists() else {}
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        # disagreements first: the team checks those before anything else
        for item in sorted(items, key=lambda i: (i.agree, i.id)):
            row = {key: getattr(item, key) for key in REVIEW_COLUMNS if hasattr(item, key)}
            row.update({"verified": "", "corrected_action": "", "notes": "", "agree": int(item.agree),
                        "has_list": int(item.has_list), "has_open": int(item.has_open),
                        "earlier_turns": " | ".join(f"{'U' if t['role'] == 'user' else 'A'}: {t['content'][:160]}"
                                                    for t in item.history)})
            for key in ("verified", "corrected_action", "notes"):
                if existing.get(item.id, {}).get(key):
                    row[key] = existing[item.id][key]
            writer.writerow(row)


def _read_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row.get("id") or f"row{n}": row for n, row in enumerate(csv.DictReader(handle)) if row.get("message") or row.get("id")}


def _flag(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "có"}


def load_items(settings: Settings | None = None, *, checked_only: bool = True) -> list[RouteItem]:
    """Drafted messages with the team's review applied, plus real messages (always test).

    With ``checked_only``: items the team verified, or, before any review, items both models agree on.
    """
    settings = settings or get_settings()
    cfg = settings.route_set
    items: list[RouteItem] = []
    sets = [(cfg.draft_file, cfg.review_file), (cfg.dialog_draft_file, cfg.dialog_review_file)]
    for draft_name, review_name in sets:
        path = settings.paths.eval / draft_name
        if not path.exists():
            continue
        review = _read_csv(settings.paths.eval / review_name) if (settings.paths.eval / review_name).exists() else {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = RouteItem(**json.loads(line))
            row = review.get(item.id, {})
            flag = str(row.get("verified", "")).strip()
            item.verified = int(flag) if flag in {"0", "1"} else None
            corrected = str(row.get("corrected_action", "")).strip()
            if corrected in LABELS:
                item.action = corrected
            item.notes = row.get("notes", "")
            items.append(item)
    if checked_only and items:
        if any(i.verified == 1 for i in items):
            items = [i for i in items if i.verified == 1]
        else:
            print("Warning: no routing item is verified yet; using the items both models agree on.")
            items = [i for i in items if i.agree and i.verified != 0]
    real_path = settings.paths.eval / cfg.real_file
    if real_path.exists():
        for n, row in enumerate(_read_csv(real_path).values(), 1):
            action = str(row.get("action", "")).strip()
            if row.get("message") and action in LABELS:
                items.append(RouteItem(
                    id=f"real{n:04d}", message=row["message"].strip(), action=action, kind="real", split="test",
                    has_list=_flag(row.get("has_list", "")), has_open=_flag(row.get("has_open", "")),
                    last_action=str(row.get("last_action", "")).strip(), verified=1,
                ))
    if not items:
        raise FileNotFoundError(f"No routing set in {settings.paths.eval}. Run: python -m newsbot.cli draft-routeset")
    return items
