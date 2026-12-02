"""The QA / retrieval evaluation set: LLM-drafted items, automatic filters, team review.

1. ``draft``: sample passages across publishers and categories; a generator LLM
   writes a question whose answer is in the passage, the short answer, and the
   sentence that proves it. Question types rotate (who/what/when/where/how many/
   why/how) and questions must be paraphrased. A share of items are *unanswerable*:
   about the passage's subject but asking something the article does not say, to
   measure whether the chatbot admits it does not know instead of inventing.
2. Filters drop items whose evidence is not copied from the passage, whose answer
   is not in the evidence, that copy the evidence into the question, that need the
   article to be understood ("trong bài này"), or that repeat another question.
3. ``qa_review.csv`` is written for the team: set ``verified`` to 1 (correct) or 0
   (wrong); ``corrected_question`` / ``corrected_answer`` override the draft.
4. ``load_items`` merges the review back; evaluation uses verified items.

    python -m newsbot.cli draft-evalset --n 300
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import random
from typing import Any, Literal

from pydantic import BaseModel, Field

from newsbot.config import Settings, get_settings
from newsbot.text import bigram_overlap, nfc, overlap_ratio, syllables

REVIEW_COLUMNS = [
    "id", "verified", "answerable", "question", "answer", "corrected_question", "corrected_answer", "notes",
    "evidence", "question_type", "lexical_overlap", "title", "url", "source", "category", "published",
]

GENERATOR_PROMPT = """Bạn soạn bộ câu hỏi kiểm thử cho hệ thống hỏi đáp tin tức tiếng Việt.
Từ ĐOẠN VĂN của một bài báo, viết MỘT câu hỏi mà người đọc báo có thể hỏi, với câu trả lời nằm trong đoạn văn.

Yêu cầu:
- Câu hỏi tự đứng được: nêu rõ chủ thể/sự kiện (tên người, tổ chức, địa điểm, sự việc). KHÔNG dùng "bài báo", \
"đoạn văn", "văn bản", "theo bài", "ông ấy", "dự án này".
- Diễn đạt lại bằng lời của người dùng, như khi gõ vào ô chat: KHÔNG lặp lại cụm từ dài (quá 3 âm tiết liên tiếp) của đoạn văn, trừ tên riêng và con số; dùng từ đồng nghĩa, đổi cấu trúc câu.
- Viết đúng LOẠI CÂU HỎI được yêu cầu nếu đoạn văn cho phép; nếu không, chọn loại phù hợp nhất. Tránh câu hỏi có/không.
- answer: câu trả lời ngắn nhất đủ ý (cụm từ hoặc con số kèm đơn vị), lấy nguyên văn từ đoạn văn nếu có thể.
- evidence: chép NGUYÊN VĂN một câu trong đoạn văn chứa câu trả lời.
- Nếu đoạn văn không có sự kiện nào phù hợp, đặt usable = false."""


UNANSWERABLE_PROMPT = """Bạn soạn câu hỏi kiểm thử cho hệ thống hỏi đáp tin tức tiếng Việt: lần này là câu hỏi KHÔNG CÓ câu trả lời trong bài.
Từ ĐOẠN VĂN, viết MỘT câu hỏi tự nhiên về cùng chủ thể/sự kiện mà người đọc có thể thắc mắc, nhưng đoạn văn và bài báo KHÔNG nêu câu trả lời (một chi tiết hợp lý chưa được đưa tin, ví dụ con số, thời điểm, lý do hay người liên quan khác).
- Câu hỏi tự đứng được: nêu rõ chủ thể/sự kiện. KHÔNG dùng "bài báo", "đoạn văn", "theo bài".
- Không hỏi điều đoạn văn đã trả lời, kể cả gián tiếp. Không hỏi về tương lai xa hay ý kiến cá nhân.
- Để answer và evidence trống. Nếu không viết được, đặt usable = false."""

QUESTION_TYPES = ("what", "why", "who", "how_many", "when", "how", "where")


class DraftItem(BaseModel):
    usable: bool = True
    question_type: Literal["who", "what", "when", "where", "how_many", "why", "how", "other"] = "other"
    question: str = Field("", description="self-contained question in Vietnamese")
    answer: str = ""
    evidence: str = Field("", description="one sentence copied verbatim from the passage")


@dataclass
class EvalItem:
    id: str
    question: str
    answer: str
    evidence: str
    article_id: str
    chunk_id: int
    passage: str
    question_type: str = "other"
    answerable: bool = True
    lexical_overlap: float = 0.0           # share of question bigrams copied from the passage
    title: str = ""
    url: str = ""
    source: str = ""
    category: str = ""
    published: str = ""
    verified: int | None = None
    notes: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


# --- filters ---------------------------------------------------------------------

_DEICTIC = ("bài báo", "đoạn văn", "văn bản", "bài viết này", "trong bài", "theo bài", "bài này")


def _squash(text: str) -> str:
    return " ".join(nfc(text).split())


def check_item(draft: DraftItem, passage: str, settings: Settings, *, answerable: bool = True) -> str | None:
    """Reason to drop a drafted item, or None when it passes."""
    if not draft.usable:
        return "generator: unusable passage"
    question, answer, evidence = draft.question.strip(), draft.answer.strip(), draft.evidence.strip()
    lowered = nfc(question).casefold()
    if any(word in lowered for word in _DEICTIC):
        return "question depends on the article"
    if bigram_overlap(question, passage) > settings.eval_set.max_question_passage_overlap:
        return "question copies the passage"
    if not answerable:
        return None if len(syllables(question)) >= 5 else "empty field"
    if not (question and answer and evidence):
        return "empty field"
    if _squash(evidence).casefold() not in _squash(passage).casefold():
        return "evidence not copied from passage"
    if overlap_ratio(answer, evidence) < 0.8:
        return "answer not in evidence"
    if overlap_ratio(question, evidence) > settings.eval_set.max_overlap_with_evidence and len(syllables(question)) > 6:
        return "question copies evidence"
    if len(syllables(answer)) > 25:
        return "answer too long"
    if overlap_ratio(answer, question) > 0.8:
        return "answer given in question"
    return None


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(syllables(a)), set(syllables(b))
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


# --- drafting ------------------------------------------------------------------------

def sample_passages(corpus, index, n: int, settings: Settings) -> list[tuple[int, int]]:
    """(article_pos, passage row) pairs, balanced over publisher x category."""
    rng = random.Random(settings.eval_set.seed)
    passages = index.passages
    long_enough = passages[passages["text"].str.split().str.len() >= settings.eval_set.min_passage_words]
    by_article: dict[int, list[int]] = {}
    for row, apos in zip(long_enough.index, long_enough["article_pos"]):
        by_article.setdefault(int(apos), []).append(int(row))
    cells: dict[tuple[str, str], list[int]] = {}
    for apos in by_article:
        key = (corpus.df.at[apos, "source"], corpus.df.at[apos, "category"])
        cells.setdefault(key, []).append(apos)
    for members in cells.values():
        rng.shuffle(members)
    order: list[int] = []
    keys = sorted(cells)
    while any(cells[k] for k in keys):
        for key in keys:
            if cells[key]:
                order.append(cells[key].pop())
    return [(apos, rng.choice(by_article[apos])) for apos in order[:n]]


def draft(corpus, index, n: int | None = None, settings: Settings | None = None, *, oversample: float = 2.5) -> Path:
    from newsbot.llm import get_llm

    settings = settings or get_settings()
    n = n or settings.eval_set.n_items
    llm = get_llm()
    model = settings.model_for(settings.eval_set.generator_model)
    out_dir = settings.paths.eval
    out_dir.mkdir(parents=True, exist_ok=True)
    kept: list[EvalItem] = []
    dropped: dict[str, int] = {}
    candidates = sample_passages(corpus, index, int(n * oversample) + 5, settings)
    rng = random.Random(settings.eval_set.seed + 1)
    want_unanswerable = round(n * settings.eval_set.unanswerable_fraction)
    for number, (apos, row) in enumerate(candidates):
        if len(kept) >= n:
            break
        record = corpus.record(apos)
        passage = str(index.passages.at[row, "text"])
        missing = want_unanswerable - sum(not k.answerable for k in kept)
        unanswerable = missing > 0 and rng.random() < missing / max(n - len(kept), 1)
        wanted_type = QUESTION_TYPES[number % len(QUESTION_TYPES)]
        user = f"Tiêu đề bài: {record['title']}\n\nĐOẠN VĂN:\n{passage}"
        if not unanswerable:
            user += f"\n\nLOẠI CÂU HỎI mong muốn: {wanted_type}"
        messages = [
            {"role": "system", "content": UNANSWERABLE_PROMPT if unanswerable else GENERATOR_PROMPT},
            {"role": "user", "content": user},
        ]
        try:
            item = llm.structured(messages, DraftItem, model=model, temperature=0.4, max_tokens=400)
        except Exception as exc:  # one bad generation should not stop the run
            dropped["generator error"] = dropped.get("generator error", 0) + 1
            print("  generator error:", exc)
            continue
        if unanswerable:
            item.answer, item.evidence, item.question_type = "", "", "unanswerable"
        reason = check_item(item, passage, settings, answerable=not unanswerable)
        if reason is None and any(_jaccard(item.question, k.question) >= settings.eval_set.near_duplicate_threshold for k in kept):
            reason = "near-duplicate question"
        if reason:
            dropped[reason] = dropped.get(reason, 0) + 1
            continue
        kept.append(EvalItem(
            id=f"qa{len(kept) + 1:04d}", question=item.question.strip(), answer=item.answer.strip(),
            evidence=item.evidence.strip(), article_id=record["article_id"],
            chunk_id=int(index.passages.at[row, "chunk_id"]), passage=passage, question_type=item.question_type,
            answerable=not unanswerable, lexical_overlap=round(bigram_overlap(item.question, passage), 3),
            title=record["title"], url=record["url"], source=record["source"], category=record["category"],
            published=record["published_display"], meta={"generator": model},
        ))
        if len(kept) % 10 == 0:
            print(f"  {len(kept)}/{n} items kept; dropped so far: {dropped}", flush=True)

    draft_path = out_dir / settings.eval_set.draft_file
    with draft_path.open("w", encoding="utf-8") as handle:
        for item in kept:
            handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
    write_review_sheet(kept, out_dir / settings.eval_set.review_file)
    (out_dir / "draft_stats.json").write_text(
        json.dumps({
            "kept": len(kept), "unanswerable": sum(not k.answerable for k in kept), "dropped": dropped,
            "question_types": {t: sum(k.question_type == t for k in kept) for t in sorted({k.question_type for k in kept})},
            "mean_lexical_overlap": round(sum(k.lexical_overlap for k in kept) / max(len(kept), 1), 3),
            "generator": model,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Kept {len(kept)} items, dropped {dropped}. Review sheet: {out_dir / settings.eval_set.review_file}")
    return draft_path


def write_review_sheet(items: list[EvalItem], path: Path) -> None:
    """Write the review CSV, keeping verdicts already entered for the same item ids."""
    existing = _read_review(path) if path.exists() else {}
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for item in items:
            row = {key: getattr(item, key, "") for key in REVIEW_COLUMNS if hasattr(item, key)}
            row.update({"verified": "", "corrected_question": "", "corrected_answer": "", "notes": ""})
            for key in ("verified", "corrected_question", "corrected_answer", "notes"):
                if existing.get(item.id, {}).get(key):
                    row[key] = existing[item.id][key]
            writer.writerow(row)


def _read_review(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["id"]: row for row in csv.DictReader(handle) if row.get("id")}


def load_items(settings: Settings | None = None, *, verified_only: bool | None = None) -> list[EvalItem]:
    """Drafted items with the team's review applied (corrections, verified flag)."""
    settings = settings or get_settings()
    verified_only = settings.evaluation.verified_only if verified_only is None else verified_only
    draft_path = settings.paths.eval / settings.eval_set.draft_file
    if not draft_path.exists():
        raise FileNotFoundError(f"No evaluation set at {draft_path}. Run: python -m newsbot.cli draft-evalset")
    review_path = settings.paths.eval / settings.eval_set.review_file
    review = _read_review(review_path) if review_path.exists() else {}
    items: list[EvalItem] = []
    with draft_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = EvalItem(**json.loads(line))
            row = review.get(item.id, {})
            flag = str(row.get("verified", "")).strip()
            item.verified = int(flag) if flag in {"0", "1"} else None
            item.question = row.get("corrected_question") or item.question
            item.answer = row.get("corrected_answer") or item.answer
            if str(row.get("answerable", "")).strip() in {"0", "1", "False", "True"}:
                item.answerable = str(row["answerable"]).strip() in {"1", "True"}
            item.notes = row.get("notes", "")
            items.append(item)
    if verified_only:
        verified = [i for i in items if i.verified == 1]
        if verified:
            return verified
        print(f"Warning: no item is marked verified=1 in {review_path}; using all {len(items)} drafted items.")
    return [i for i in items if i.verified != 0]
