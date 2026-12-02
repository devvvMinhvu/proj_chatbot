"""Routing without asking the chat model to fill a form (``router.method: hybrid``).

1. **Rules** (:mod:`newsbot.slots`) read the details the message states: article numbers, the open
   article, publishers, categories, time, counts. A filter exists only if the user's words contain it.
   A message that only narrows the previous list ("chỉ lấy báo Tuổi Trẻ thôi", "5 bài thôi",
   "bài khác") keeps the previous action and query.
2. **The action** gets two votes from models that are loaded anyway:
   * a logistic regression over the embedding model's vector of the message (details masked) plus the
     conversation context, trained on the labeled routing set (:mod:`newsbot.eval.route_set`);
   * the chat model choosing one letter, with the most similar labeled messages as examples; the
     probability of each letter comes from the server's log probabilities.
   When they agree, or one is sure, that action is taken; when neither is sure, the assistant asks.
3. **The query**: after earlier turns the chat model rewrites the message into a self-contained
   request (plain text, which it does well); otherwise the message itself is used.

Without a trained classifier the chat-model vote decides alone; ``router.method: llm`` restores the
original JSON-plan router for comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import cached_property
import json
from pathlib import Path
from typing import Any

import numpy as np

from newsbot.config import Settings
from newsbot.slots import SlotReader, Slots

# What each action means, for the chat model's vote (first) and for asking the user (second).
ACTION_GUIDE: dict[str, tuple[str, str]] = {
    "search": ("muốn xem DANH SÁCH các bài báo về một chủ đề, người hay sự kiện", "tìm các bài báo về chủ đề này"),
    "latest": ("muốn xem tin MỚI NHẤT, có thể theo chủ đề, báo, chuyên mục hoặc ngày", "xem tin mới nhất"),
    "answer": ("hỏi một thông tin cụ thể (ai, gì, bao nhiêu, khi nào, ở đâu, thế nào) và cần câu trả lời",
               "trả lời câu hỏi này từ các bài báo"),
    "explain": ("muốn HIỂU một vấn đề: bối cảnh, nguyên nhân, ý nghĩa, ảnh hưởng, khái niệm",
                "giải thích bối cảnh của vấn đề này"),
    "summarize": ("muốn tóm tắt một hay vài bài", "tóm tắt bài báo"),
    "show_article": ("muốn mở, đọc toàn văn một bài", "mở toàn văn bài báo"),
    "compare": ("muốn so sánh hai hay nhiều bài", "so sánh các bài"),
    "classify": ("muốn biết một bài hoặc đoạn văn thuộc chuyên mục/chủ đề nào", "phân loại chủ đề"),
    "recommend": ("nhờ gợi ý bài nên đọc, không nêu chủ đề cụ thể", "gợi ý vài bài nên đọc"),
    "similar": ("muốn tìm bài tương tự một bài cụ thể", "tìm bài tương tự"),
    "chat": ("trò chuyện: chào hỏi, cảm ơn, khen chê, hỏi ý kiến, hỏi trợ lý làm được gì", "trò chuyện"),
}
LABELS = list(ACTION_GUIDE)
LETTERS = [chr(ord("A") + i) for i in range(len(LABELS))]
LIST_ACTIONS = ("search", "latest", "recommend", "similar")
QUERY_ACTIONS = ("search", "latest", "answer", "explain")
MODEL_FILE = "router.joblib"

VOTE_PROMPT = """Bạn phân loại tin nhắn người dùng gửi cho một trợ lý đọc báo tiếng Việt. Chọn MỘT chữ cái cho \
điều người dùng muốn trợ lý làm:
{options}
Chỉ trả lời đúng một chữ cái."""

REWRITE_PROMPT = """Viết lại tin nhắn cuối cùng của người dùng thành một yêu cầu tự hiểu được khi đứng một mình: \
thay "nó", "vụ đó", "ông ấy", "còn ... thì sao"... bằng chủ thể cụ thể trong hội thoại. Giữ nguyên ý, giữ tiếng Việt, \
không trả lời câu hỏi. Nếu tin nhắn đã tự hiểu được thì chép lại nguyên văn. Chỉ trả về câu đã viết lại."""


@dataclass
class Context:
    """What the screen shows when the message arrives."""

    has_list: bool = False
    has_open: bool = False
    last_action: str = ""

    def describe(self) -> str:
        parts = ["đang có danh sách bài đánh số" if self.has_list else "chưa có danh sách bài"]
        parts.append("đang mở một bài" if self.has_open else "không mở bài nào")
        if self.last_action:
            parts.append(f"yêu cầu trước: {self.last_action}")
        return "; ".join(parts)


def context_features(ctx: Context, slots: Slots) -> np.ndarray:
    """Context the classifier sees next to the message vector."""
    refs = len(slots.article_refs)
    flags = [ctx.has_list, ctx.has_open, refs == 1, refs >= 2, slots.use_open_article,
             slots.has_filters, slots.count is not None, slots.more, slots.refine, not slots.topic]
    last = [ctx.last_action == label for label in LABELS] + [not ctx.last_action]
    return np.asarray(flags + last, dtype=np.float32)


def combine(p_clf: dict[str, float], p_llm: dict[str, float], settings: Settings) -> tuple[str | None, float, str]:
    """(action or None to ask, confidence, how it was decided) from the two votes."""
    cfg = settings.router
    if not p_clf and not p_llm:
        return None, 0.0, "no vote"
    if not p_clf or not p_llm:
        votes = p_clf or p_llm
        best = max(votes, key=votes.get)
        decided = "classifier only" if p_clf else "chat model only"
        return (best if votes[best] >= cfg.min_confidence else None), votes[best], decided
    a, b = max(p_clf, key=p_clf.get), max(p_llm, key=p_llm.get)
    if a == b:
        return a, max(p_clf[a], p_llm[b]), "agree"
    if max(p_clf[a], p_llm[b]) >= cfg.strong_vote:
        return (a, p_clf[a], "classifier sure") if p_clf[a] >= p_llm[b] else (b, p_llm[b], "chat model sure")
    w = cfg.classifier_weight
    mixed = {k: w * p_clf.get(k, 0.0) + (1 - w) * p_llm.get(k, 0.0) for k in set(p_clf) | set(p_llm)}
    best = max(mixed, key=mixed.get)
    return (best if mixed[best] >= cfg.min_confidence else None), mixed[best], "weighted"


def narrows_previous(slots: Slots, ctx: Context) -> bool:
    """The message only filters, counts or extends the previous list ("chỉ lấy báo Tuổi Trẻ", "bài khác").

    A category with no refine cue names a new subject ("tin thể thao tuần này"), so it is a new request.
    """
    filters_only = (slots.has_filters or slots.count is not None) and not slots.categories
    narrows = slots.refine or slots.more or filters_only
    return ctx.last_action in LIST_ACTIONS and narrows and not slots.topic and not slots.article_refs


def clean_rewrite(text: str, message: str) -> str:
    """The rewritten request, or the original message when the model answered instead of rewriting
    (markdown, several lines, a list, or far longer than the message)."""
    lines = [line.strip() for line in (text or "").strip().splitlines() if line.strip()]
    if len(lines) != 1:
        return message
    line = lines[0].strip("\"'“” ")
    words, limit = len(line.split()), max(25, 3 * len(message.split()))
    if not line or "**" in line or line.startswith(("-", "*", "#")) or words > limit:
        return message
    return line


def top(probs: dict[str, float], n: int = 3) -> list[tuple[str, float]]:
    return [(k, round(v, 3)) for k, v in sorted(probs.items(), key=lambda kv: -kv[1])[:n]]


# --- the classifier -----------------------------------------------------------------------------

def model_path(settings: Settings) -> Path:
    return settings.paths.models / MODEL_FILE


def features(texts: list[str], extra: np.ndarray, embedder) -> np.ndarray:
    vectors = embedder.encode_queries(texts)
    return np.hstack([np.asarray(vectors, dtype=np.float32), extra])


def train(items, reader: SlotReader, settings: Settings, *, embedder=None, today: date | None = None) -> dict[str, Any]:
    """Fit the action classifier on the training split of the routing set; score it on the test split."""
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    if embedder is None:
        from newsbot.models import get_embedder

        embedder = get_embedder()
    today = today or date.today()

    def prepare(rows):
        slots = [reader.read(r.message, today=today, n_items=10 if r.has_list else 0) for r in rows]
        extra = np.vstack([context_features(Context(r.has_list, r.has_open, r.last_action), s)
                           for r, s in zip(rows, slots)]) if rows else np.zeros((0, 0))
        return [s.masked for s in slots], extra

    train_rows = [r for r in items if r.split != "test" and r.action in LABELS]
    test_rows = [r for r in items if r.split == "test" and r.action in LABELS]
    if len({r.action for r in train_rows}) < 2:
        raise ValueError("The routing set needs labeled messages for at least two actions. "
                         "Run: python -m newsbot.cli draft-routeset")
    texts, extra = prepare(train_rows)
    X = features(texts, extra, embedder)
    y = np.asarray([r.action for r in train_rows])
    folds = min(5, int(min(np.unique(y, return_counts=True)[1])))
    best_c, best_score = settings.router.c_grid[0], -1.0
    if folds >= 2:
        for c in settings.router.c_grid:
            model = LogisticRegression(C=c, max_iter=3000, class_weight="balanced")
            score = cross_val_score(model, X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=0),
                                    scoring="f1_macro").mean()
            if score > best_score:
                best_c, best_score = c, float(score)
    model = LogisticRegression(C=best_c, max_iter=3000, class_weight="balanced").fit(X, y)
    metrics: dict[str, Any] = {"embedding_model": settings.embedding.model, "C": best_c,
                               "cv_macro_f1": best_score, "train_items": len(train_rows)}
    if test_rows:
        t_texts, t_extra = prepare(test_rows)
        pred = model.predict(features(t_texts, t_extra, embedder))
        gold = [r.action for r in test_rows]
        metrics["test"] = {"items": len(test_rows), "accuracy": float(accuracy_score(gold, pred)),
                           "macro_f1": float(f1_score(gold, pred, average="macro"))}
    examples = {"messages": [r.message for r in train_rows], "actions": [r.action for r in train_rows],
                "vectors": X[:, : X.shape[1] - extra.shape[1]].astype(np.float16)}
    path = model_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "embedding_model": settings.embedding.model, "examples": examples}, path)
    path.with_suffix(".metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Router classifier: C={best_c}, CV macro-F1 {best_score:.3f}"
          + (f", test accuracy {metrics['test']['accuracy']:.3f} on {len(test_rows)} items" if test_rows else "")
          + f" -> {path}")
    return metrics


# --- routing -----------------------------------------------------------------------------------------

class HybridRouter:
    def __init__(self, settings: Settings, reader: SlotReader, llm_getter, embedder_getter=None) -> None:
        self.settings = settings
        self.reader = reader
        self._llm = llm_getter
        self._embedder = embedder_getter

    @cached_property
    def bundle(self) -> dict[str, Any] | None:
        import joblib

        path = model_path(self.settings)
        if not path.exists():
            return None
        bundle = joblib.load(path)
        return bundle if bundle.get("embedding_model") == self.settings.embedding.model else None

    def embedder(self):
        if self._embedder is not None:
            return self._embedder()
        from newsbot.models import get_embedder

        return get_embedder()

    # --- votes --------------------------------------------------------------------------------------

    def classifier_vote(self, slots: Slots, ctx: Context) -> tuple[dict[str, float], np.ndarray | None]:
        if self.bundle is None:
            return {}, None
        model = self.bundle["model"]
        X = features([slots.masked], context_features(ctx, slots)[None, :], self.embedder())
        probs = model.predict_proba(X)[0]
        dim = X.shape[1] - len(context_features(ctx, slots))
        return {str(c): float(p) for c, p in zip(model.classes_, probs)}, X[0, :dim]

    def examples(self, vector: np.ndarray | None, k: int) -> list[tuple[str, str]]:
        if self.bundle is None or vector is None or k <= 0:
            return []
        ex = self.bundle["examples"]
        sims = ex["vectors"].astype(np.float32) @ vector
        order = np.argsort(-sims)[:k][::-1]           # most similar last, next to the message
        return [(ex["messages"][i], ex["actions"][i]) for i in order]

    def llm_vote(self, message: str, ctx: Context, examples: list[tuple[str, str]],
                 previous: str = "") -> dict[str, float]:
        options = "\n".join(f"{letter}. {ACTION_GUIDE[label][0]}" for letter, label in zip(LETTERS, LABELS))
        letter_of = dict(zip(LABELS, LETTERS))
        lines = [f"Bối cảnh: {ctx.describe()}."]
        if previous:
            lines.append(f"Tin nhắn trước của người dùng: {previous}")
        if examples:
            lines.append("Ví dụ đã phân loại:")
            lines += [f"- \"{m}\" -> {letter_of[a]}" for m, a in examples if a in letter_of]
        lines.append(f"Tin nhắn: \"{message}\"\nChữ cái:")
        messages = [{"role": "system", "content": VOTE_PROMPT.format(options=options)},
                    {"role": "user", "content": "\n".join(lines)}]
        try:
            probs = self._llm().choose(messages, LETTERS, model=self.settings.model_for(self.settings.router.model))
        except Exception as exc:  # no vote is better than no reply
            print("router: chat-model vote failed:", exc)
            return {}
        return {LABELS[LETTERS.index(k)]: v for k, v in probs.items()}

    def rewrite(self, message: str, history: list[dict[str, str]]) -> str:
        """The message made self-contained. Only a message that points back ("nó", "vụ đó", "còn ... thì
        sao") goes to the chat model; anything that reads like an answer instead of a request is discarded."""
        turns = history[-self.settings.router.history_turns:]
        if not any(t["role"] == "user" for t in turns) or not self.reader.refers_back(message):
            return message
        convo = "\n".join(f"{'Người dùng' if t['role'] == 'user' else 'Trợ lý'}: {t['content'][:400]}" for t in turns)
        try:
            text = self._llm().complete(
                [{"role": "system", "content": REWRITE_PROMPT},
                 {"role": "user", "content": f"HỘI THOẠI:\n{convo}\n\nTIN NHẮN CUỐI: {message}"}],
                model=self.settings.model_for(self.settings.router.model), temperature=0.0, max_tokens=80,
            )
        except Exception:
            return message
        return clean_rewrite(text, message)

    # --- the decision -------------------------------------------------------------------------------

    def route(self, message: str, *, today: date, n_items: int, has_open: bool, last_plan: dict[str, Any] | None,
              history: list[dict[str, str]]) -> tuple[dict[str, Any], dict[str, Any]]:
        slots = self.reader.read(message, today=today, n_items=n_items)
        last_plan = last_plan or {}
        ctx = Context(has_list=n_items > 0, has_open=has_open, last_action=last_plan.get("action", ""))
        info: dict[str, Any] = {"method": "hybrid", "slots": {k: v for k, v in vars(slots).items() if v not in (None, [], "", False)}}
        fields: dict[str, Any] = {
            "article_refs": slots.article_refs, "use_open_article": slots.use_open_article,
            "sources": slots.sources, "exclude_sources": slots.exclude_sources, "categories": slots.categories,
            "date_from": slots.date_from, "date_to": slots.date_to, "count": slots.count,
            "summary_sentences": slots.summary_sentences, "more": slots.more,
        }

        if narrows_previous(slots, ctx):
            # Same request, new filters or more results: keep what was not restated.
            info["decided"] = "rule: narrows the previous list"
            restated = {"sources": slots.sources or slots.exclude_sources,
                        "exclude_sources": slots.sources or slots.exclude_sources,
                        "date_from": slots.date_from or slots.date_to, "date_to": slots.date_from or slots.date_to}
            for key in ("sources", "exclude_sources", "categories", "date_from", "date_to", "count"):
                if not fields[key] and not restated.get(key) and last_plan.get(key):
                    fields[key] = last_plan[key]
            return {"action": ctx.last_action, "query": last_plan.get("query", ""), **fields}, info

        p_clf, vector = self.classifier_vote(slots, ctx)
        previous = next((t["content"] for t in reversed(history) if t["role"] == "user"), "")
        p_llm = self.llm_vote(message, ctx, self.examples(vector, self.settings.router.fewshot_examples), previous)
        action, confidence, decided = combine(p_clf, p_llm, self.settings)
        info.update({"classifier": top(p_clf), "chat_model": top(p_llm), "confidence": round(confidence, 3),
                     "decided": decided})
        if action is None:
            ranked = sorted(set(p_clf) | set(p_llm), key=lambda k: -(p_clf.get(k, 0) + p_llm.get(k, 0)))[:2]
            options = " hay ".join(ACTION_GUIDE[k][1] for k in ranked) if ranked else "tìm tin hay trò chuyện"
            return {"action": "clarify", "reply": f"Mình chưa chắc ý bạn: bạn muốn mình {options}?", **fields}, info

        if action in QUERY_ACTIONS:
            # "tin mới nhất" has no topic to search for
            query = "" if action == "latest" and not slots.topic else self.rewrite(message, history)
        elif action in ("summarize", "show_article", "classify") and not (slots.article_refs or slots.use_open_article):
            query = self.rewrite(message, history) if action != "classify" else message
        else:
            query = ""
        if action not in LIST_ACTIONS:
            fields["count"] = None
        return {"action": action, "query": query, **fields}, info
