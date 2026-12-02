"""The QA / retrieval evaluation set: LLM-drafted items, automatic filters, team review.

1. ``draft``: sample passages across publishers and categories; a generator LLM
   writes a question whose answer is in the passage, the short answer, and the
   sentence that proves it.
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
from newsbot.text import nfc, overlap_ratio, syllables

REVIEW_COLUMNS = [
    "id", "verified", "question", "answer", "corrected_question", "corrected_answer", "notes",
    "evidence", "question_type", "title", "url", "source", "category", "published",
]

GENERATOR_PROMPT = """Bạn soạn bộ câu hỏi kiểm thử cho hệ thống hỏi đáp tin tức tiếng Việt.
Từ ĐOẠN VĂN của một bài báo, viết MỘT câu hỏi mà người đọc báo có thể hỏi, với câu trả lời nằm trong đoạn văn.

Yêu cầu:
- Câu hỏi tự đứng được: nêu rõ chủ thể/sự kiện (tên người, tổ chức, địa điểm, sự việc). KHÔNG dùng "bài báo", \
"đoạn văn", "văn bản", "theo bài", "ông ấy", "dự án này".
- Không chép nguyên câu trong đoạn văn; diễn đạt tự nhiên như người dùng gõ.
- Ưu tiên câu hỏi về sự kiện cụ thể: ai, cái gì, khi nào, ở đâu, bao nhiêu, vì sao. Tránh câu hỏi có/không.
- answer: câu trả lời ngắn nhất đủ ý (cụm từ hoặc con số kèm đơn vị), lấy nguyên văn từ đoạn văn nếu có thể.
- evidence: chép NGUYÊN VĂN một câu trong đoạn văn chứa câu trả lời.
- Nếu đoạn văn không có sự kiện nào phù hợp, đặt usable = false."""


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


def check_item(draft: DraftItem, passage: str, settings: Settings) -> str | None:
    """Reason to drop a drafted item, or None when it passes."""
    if not draft.usable:
        return "generator: unusable passage"
    question, answer, evidence = draft.question.strip(), draft.answer.strip(), draft.evidence.strip()
    if not (question and answer and evidence):
        return "empty field"
    if _squash(evidence).casefold() not in _squash(passage).casefold():
        return "evidence not copied from passage"
    if overlap_ratio(answer, evidence) < 0.8:
        return "answer not in evidence"
    if overlap_ratio(question, evidence) > settings.eval_set.max_overlap_with_evidence and len(syllables(question)) > 6:
        return "question copies evidence"
    lowered = nfc(question).casefold()
    if any(word in lowered for word in _DEICTIC):
        return "question depends on the article"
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


def draft(corpus, index, n: int | None = None, settings: Settings | None = None, *, oversample: float = 1.6) -> Path:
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
    for apos, row in candidates:
        if len(kept) >= n:
            break
        record = corpus.record(apos)
        passage = str(index.passages.at[row, "text"])
        messages = [
            {"role": "system", "content": GENERATOR_PROMPT},
            {"role": "user", "content": f"Tiêu đề bài: {record['title']}\n\nĐOẠN VĂN:\n{passage}"},
        ]
        try:
            item = llm.structured(messages, DraftItem, model=model, temperature=0.3, max_tokens=400)
        except Exception as exc:  # one bad generation should not stop the run
            dropped["generator error"] = dropped.get("generator error", 0) + 1
            print("  generator error:", exc)
            continue
        reason = check_item(item, passage, settings)
        if reason is None and any(_jaccard(item.question, k.question) >= settings.eval_set.near_duplicate_threshold for k in kept):
            reason = "near-duplicate question"
        if reason:
            dropped[reason] = dropped.get(reason, 0) + 1
            continue
        kept.append(EvalItem(
            id=f"qa{len(kept) + 1:04d}", question=item.question.strip(), answer=item.answer.strip(),
            evidence=item.evidence.strip(), article_id=record["article_id"],
            chunk_id=int(index.passages.at[row, "chunk_id"]), passage=passage, question_type=item.question_type,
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
        json.dumps({"kept": len(kept), "dropped": dropped, "generator": model}, ensure_ascii=False, indent=2),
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
            item.notes = row.get("notes", "")
            items.append(item)
    if verified_only:
        verified = [i for i in items if i.verified == 1]
        if verified:
            return verified
        print(f"Warning: no item is marked verified=1 in {review_path}; using all {len(items)} drafted items.")
    return [i for i in items if i.verified != 0]
