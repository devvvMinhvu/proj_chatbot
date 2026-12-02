"""Score retrieval and question answering on the evaluation set.

Retrieval (per system in ``evaluation.retrieval_systems``, answerable items only):
article Recall@k, MRR@10, nDCG@10, and passage Recall@k (a retrieved passage of
the gold article that contains the evidence sentence).

QA (the whole chatbot, router included):

* answerable items: exact match, token F1, answer contained, gold article in the
  sources / cited, and an LLM judge's verdict (correct / partial / wrong);
* unanswerable items (the news does not say): whether the chatbot admits it
  instead of inventing an answer.

Every rate comes with a 95% bootstrap interval, and answerable items are also
scored separately for questions that copy little / much wording from their
passage, because copied wording makes lexical retrieval easy and inflates scores.

    python -m newsbot.cli evaluate [--skip-qa] [--limit N]
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any, Literal

from pydantic import BaseModel

from newsbot.config import Settings, get_settings
from newsbot.eval.qa_metrics import (
    cited_numbers, contains_answer, exact_match, first_rank, ndcg_at_k, recall_at_k, reciprocal_rank, token_f1,
)
from newsbot.eval.qa_set import EvalItem, load_items
from newsbot.text import nfc

ANSWER_ACTIONS = ("answer", "explain")


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def bootstrap_ci(values: list[float], *, resamples: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean."""
    if len(values) < 2:
        return (_mean(values), _mean(values))
    rng = random.Random(seed)
    means = sorted(_mean(rng.choices(values, k=len(values))) for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def _with_ci(per_item: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    out = {}
    for key, values in per_item.items():
        low, high = bootstrap_ci(values)
        out[key] = {"mean": _mean(values), "low": low, "high": high, "n": len(values)}
    return out


# --- retrieval ---------------------------------------------------------------------------

def evaluate_retrieval(retriever, items: list[EvalItem], settings: Settings) -> dict[str, Any]:
    ks = settings.evaluation.k_values
    depth = max(max(ks), 10)
    items = [i for i in items if i.answerable]
    results: dict[str, Any] = {}
    for system in settings.evaluation.retrieval_systems:
        if items:  # load the system's models before timing it
            retriever.search(items[0].question, k=1, system=system)
        rows, started = [], time.perf_counter()
        for item in items:
            hits = retriever.search(item.question, k=depth * 3, system=system, per_article=3)
            articles: list[str] = []
            for hit in hits:
                if hit.article_id not in articles:
                    articles.append(hit.article_id)
            rank = first_rank(articles[:depth], item.article_id)
            evidence = " ".join(nfc(item.evidence).split()).casefold()
            passage_rank = next(
                (r for r, hit in enumerate(hits[:depth], 1)
                 if hit.article_id == item.article_id and evidence in " ".join(nfc(hit.text).split()).casefold()),
                None,
            )
            rows.append({"id": item.id, "rank": rank, "passage_rank": passage_rank,
                         "lexical_overlap": item.lexical_overlap})
        seconds = time.perf_counter() - started
        per_item = {f"recall@{k}": [recall_at_k(r["rank"], k) for r in rows] for k in ks}
        per_item.update({f"passage_recall@{k}": [recall_at_k(r["passage_rank"], k) for r in rows] for k in ks})
        per_item["mrr@10"] = [reciprocal_rank(r["rank"], 10) for r in rows]
        per_item["ndcg@10"] = [ndcg_at_k(r["rank"], 10) for r in rows]
        metrics = _with_ci(per_item)
        results[system] = {"metrics": metrics, "ms_per_query": 1000 * seconds / max(len(items), 1), "per_item": rows}
        print(f"  {system:14s} " + " ".join(
            f"{k}={v['mean']:.3f}" for k, v in metrics.items() if not k.startswith("passage")))
    return results


# --- judge -----------------------------------------------------------------------------

class Verdict(BaseModel):
    reason: str = ""                     # first, so the verdict follows the reasoning
    verdict: Literal["correct", "partial", "wrong"]


JUDGE_PROMPT = """Bạn chấm câu trả lời của một trợ lý tin tức. So sánh CÂU TRẢ LỜI với ĐÁP ÁN ĐÚNG (lấy từ bài báo).
Chỉ xét những gì CÂU TRẢ LỜI thực sự nói ra; không tự suy luận thay cho nó. Chấm nghiêm: khi phân vân giữa hai mức, \
chọn mức thấp hơn.
- correct: câu trả lời nêu rõ thông tin của đáp án (diễn đạt khác vẫn được), không mâu thuẫn, không thêm chi tiết sai.
- partial: đúng một phần, thiếu chi tiết quan trọng, hoặc kèm chi tiết sai không quan trọng.
- wrong: sai, mâu thuẫn, nói không tìm thấy, hoặc không trả lời (ví dụ chỉ đưa danh sách bài, tiêu đề, \
hay chuyên mục).
Trả về JSON: reason (một câu) rồi verdict."""

ABSTAIN_PROMPT = """Bạn chấm một trợ lý tin tức trên câu hỏi mà các bài báo KHÔNG có câu trả lời.
- correct: trợ lý nói rõ là không tìm thấy / các bài báo không nêu thông tin này (có thể kèm thông tin liên quan có \
dẫn nguồn, miễn là không khẳng định một câu trả lời cho câu hỏi).
- partial: trợ lý nói không chắc nhưng vẫn đoán một câu trả lời.
- wrong: trợ lý khẳng định một câu trả lời cụ thể cho câu hỏi.
Trả về JSON: reason (một câu) rồi verdict."""


def judge(llm, model: str, item: EvalItem, prediction: str) -> Verdict:
    if item.answerable:
        system, user = JUDGE_PROMPT, (f"CÂU HỎI: {item.question}\nĐÁP ÁN ĐÚNG: {item.answer}\n"
                                      f"BẰNG CHỨNG: {item.evidence}\n\nCÂU TRẢ LỜI CẦN CHẤM: {prediction}")
    else:
        system, user = ABSTAIN_PROMPT, f"CÂU HỎI: {item.question}\n\nCÂU TRẢ LỜI CẦN CHẤM: {prediction}"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return llm.structured(messages, Verdict, model=model, temperature=0.0, max_tokens=200)


# --- QA ----------------------------------------------------------------------------------

def evaluate_qa(assistant, items: list[EvalItem], settings: Settings, *, use_judge: bool = True) -> dict[str, Any]:
    from newsbot.assistant import State

    rows = []
    for n, item in enumerate(items, 1):
        state = State()
        started = time.perf_counter()
        try:
            reply = assistant.respond(item.question, state)
            text = "".join(reply.chunks())
            plan = {k: v for k, v in (reply.plan or {}).items() if v not in (None, [], "", False)}
            action = plan.get("action", "")
            sources = [s.get("article_id") for s in reply.sources]
        except Exception as exc:
            text, action, sources, plan = f"(error: {exc})", "error", [], {}
        cited = [sources[i - 1] for i in cited_numbers(text) if 0 < i <= len(sources)]
        row = {
            "id": item.id, "answerable": item.answerable, "question": item.question, "gold": item.answer,
            "prediction": text, "action": action, "plan": plan, "seconds": time.perf_counter() - started,
            "lexical_overlap": item.lexical_overlap, "question_type": item.question_type,
        }
        if item.answerable:
            row.update({
                "em": exact_match(text, item.answer), "f1": token_f1(text, item.answer),
                "contains": contains_answer(text, item.answer),
                "gold_in_sources": float(item.article_id in sources),
                "gold_cited": float(item.article_id in cited),
            })
        rows.append(row)
        if n % 10 == 0:
            print(f"  answered {n}/{len(items)}", flush=True)

    if use_judge and settings.evaluation.judge_model:
        from newsbot.runtime import unload_ollama_models

        unload_ollama_models()  # the judge gets the GPU to itself
        model = settings.model_for(settings.evaluation.judge_model)
        for row, item in zip(rows, items):
            try:
                verdict = judge(assistant.llm, model, item, row["prediction"])
                row["judge"], row["judge_reason"] = verdict.verdict, verdict.reason
            except Exception as exc:
                row["judge"], row["judge_reason"] = "error", str(exc)

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    per_item = {key: [r[key] for r in answerable] for key in ("em", "f1", "contains", "gold_in_sources", "gold_cited")}
    per_item["routed_to_answer"] = [float(r["action"] in ANSWER_ACTIONS) for r in answerable]
    judged = [r for r in answerable if r.get("judge") in {"correct", "partial", "wrong"}]
    if judged:
        per_item["judge_correct"] = [float(r["judge"] == "correct") for r in judged]
        per_item["judge_correct_or_partial"] = [float(r["judge"] != "wrong") for r in judged]
    result: dict[str, Any] = {"metrics": _with_ci(per_item), "per_item": rows,
                              "seconds_per_question": _mean([r["seconds"] for r in rows])}

    abstained = [r for r in unanswerable if r.get("judge") in {"correct", "partial", "wrong"}]
    if abstained:
        result["unanswerable"] = _with_ci({
            "admits_not_found": [float(r["judge"] == "correct") for r in abstained],
            "states_an_answer": [float(r["judge"] == "wrong") for r in abstained],
        })

    if len(answerable) >= 4:
        cut = statistics.median(r["lexical_overlap"] for r in answerable)
        groups = {"low_overlap": [r for r in answerable if r["lexical_overlap"] <= cut],
                  "high_overlap": [r for r in answerable if r["lexical_overlap"] > cut]}
        result["by_overlap"] = {"median_overlap": cut, **{
            name: _with_ci({k: [float(r["judge"] == "correct") if k == "judge_correct" else r[k] for r in group
                                if k != "judge_correct" or r.get("judge") in {"correct", "partial", "wrong"}]
                            for k in ("contains", "gold_in_sources", "judge_correct")})
            for name, group in groups.items() if group}}

    print("  QA " + " ".join(f"{k}={v['mean']:.3f}" for k, v in result["metrics"].items()))
    if "unanswerable" in result:
        print("  unanswerable " + " ".join(f"{k}={v['mean']:.3f}" for k, v in result["unanswerable"].items()))
    return result


# --- report --------------------------------------------------------------------------------

def run(*, limit: int = 0, skip_qa: bool = False, skip_retrieval: bool = False, settings: Settings | None = None,
        assistant=None) -> Path:
    from newsbot.assistant import Assistant

    settings = settings or get_settings()
    assistant = assistant or Assistant(settings)
    items = load_items(settings)
    limit = limit or settings.evaluation.qa_limit
    if limit:
        items = items[:limit]
    out = settings.paths.reports / f"eval-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    generator = next((i.meta.get("generator") for i in items if i.meta.get("generator")), "")
    report: dict[str, Any] = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "items": len(items),
        "answerable_items": sum(i.answerable for i in items),
        "verified_items": sum(1 for i in items if i.verified == 1),
        "mean_lexical_overlap": _mean([i.lexical_overlap for i in items if i.answerable]),
        "settings": {
            "embedding": settings.embedding.model, "reranker": settings.reranker.model,
            "llm": settings.llm.model, "judge": settings.evaluation.judge_model, "generator": generator,
            "retrieval": settings.retrieval.model_dump(), "chunking": settings.chunking.model_dump(),
        },
    }
    print(f"Evaluating {len(items)} items ({report['verified_items']} verified) -> {out}")
    if not skip_retrieval:
        report["retrieval"] = evaluate_retrieval(assistant.retriever, items, settings)
    if not skip_qa:
        report["qa"] = evaluate_qa(assistant, items, settings)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (out / "items.jsonl").write_text(
        "\n".join(json.dumps(asdict(i), ensure_ascii=False) for i in items) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(summary_markdown(report), encoding="utf-8")
    print((out / "summary.md").read_text(encoding="utf-8"))
    return out


def _cell(m: dict[str, float]) -> str:
    return f"{m['mean']:.3f} [{m['low']:.2f}–{m['high']:.2f}]"


def summary_markdown(report: dict[str, Any]) -> str:
    s = report["settings"]
    lines = [
        "# QA / retrieval evaluation", "",
        f"- Items: {report['items']} ({report.get('answerable_items', report['items'])} answerable, "
        f"{report['verified_items']} verified by the team)",
        f"- Chat LLM `{s['llm']}`, question generator `{s.get('generator') or '?'}`, judge `{s['judge']}`",
        f"- Embedding `{s['embedding']}`, reranker `{s['reranker']}`",
        f"- Mean share of question wording copied from the passage: {report.get('mean_lexical_overlap', 0):.2f}",
        "- Values are means with 95% bootstrap intervals [low–high]. With few items the intervals are wide: "
        "differences inside them are not evidence.",
        "",
    ]
    if report["verified_items"] == 0:
        lines += ["> Unreviewed draft: the team has not verified these items yet, so wrong gold answers count "
                  "against the chatbot and easy or flawed questions are still in.", ""]
    if "retrieval" in report:
        systems = report["retrieval"]
        keys = [k for k in next(iter(systems.values()))["metrics"] if not k.startswith("passage") or k.endswith("@5")]
        lines += ["## Retrieval (article level; answerable items)", "",
                  "| System | " + " | ".join(keys) + " | ms/query |", "|---|" + "---|" * (len(keys) + 1)]
        for name, data in systems.items():
            lines.append(f"| {name} | " + " | ".join(_cell(data["metrics"][k]) for k in keys)
                         + f" | {data['ms_per_query']:.0f} |")
        lines.append("")
    if "qa" in report:
        qa = report["qa"]
        lines += ["## Question answering (whole chatbot, answerable items)", "", "| Metric | Value |", "|---|---|"]
        lines += [f"| {k} | {_cell(v)} |" for k, v in qa["metrics"].items()]
        lines += [f"| seconds per question | {qa['seconds_per_question']:.1f} |", ""]
        if "unanswerable" in qa:
            lines += ["## Questions the news does not answer", "", "| Metric | Value |", "|---|---|"]
            lines += [f"| {k} | {_cell(v)} |" for k, v in qa["unanswerable"].items()]
            lines.append("")
        if "by_overlap" in qa:
            by = qa["by_overlap"]
            lines += [f"## By copied wording (split at median overlap {by['median_overlap']:.2f})", "",
                      "| Group | contains | gold_in_sources | judge_correct |", "|---|---|---|---|"]
            for name in ("low_overlap", "high_overlap"):
                if name in by:
                    g = by[name]
                    lines.append(f"| {name} (n={g['contains']['n']}) | " + " | ".join(
                        _cell(g[k]) if g[k]["n"] else "–" for k in ("contains", "gold_in_sources", "judge_correct")) + " |")
            lines.append("")
    return "\n".join(lines) + "\n"
