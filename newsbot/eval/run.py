"""Score retrieval and question answering on the evaluation set.

Retrieval (per system in ``evaluation.retrieval_systems``): article Recall@k, MRR@10,
nDCG@10, and passage Recall@k (a retrieved passage of the gold article that
contains the evidence sentence).

QA (the whole chatbot, router included): exact match, token F1, answer contained,
gold article cited, and an LLM judge's verdict (correct / partial / wrong).

    python -m newsbot.cli evaluate [--skip-qa] [--limit N]
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any, Literal

from pydantic import BaseModel

from newsbot.config import Settings, get_settings
from newsbot.eval.qa_metrics import (
    cited_numbers, contains_answer, exact_match, first_rank, ndcg_at_k, recall_at_k, reciprocal_rank, token_f1,
)
from newsbot.eval.qa_set import EvalItem, load_items
from newsbot.text import nfc


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate_retrieval(retriever, items: list[EvalItem], settings: Settings) -> dict[str, Any]:
    ks = settings.evaluation.k_values
    depth = max(max(ks), 10)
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
            rows.append({"id": item.id, "rank": rank, "passage_rank": passage_rank})
        seconds = time.perf_counter() - started
        metrics = {f"recall@{k}": _mean([recall_at_k(r["rank"], k) for r in rows]) for k in ks}
        metrics.update({f"passage_recall@{k}": _mean([recall_at_k(r["passage_rank"], k) for r in rows]) for k in ks})
        metrics["mrr@10"] = _mean([reciprocal_rank(r["rank"], 10) for r in rows])
        metrics["ndcg@10"] = _mean([ndcg_at_k(r["rank"], 10) for r in rows])
        metrics["ms_per_query"] = 1000 * seconds / max(len(items), 1)
        results[system] = {"metrics": metrics, "per_item": rows}
        print(f"  {system:14s} " + " ".join(f"{k}={v:.3f}" for k, v in metrics.items() if not k.startswith("passage")))
    return results


class Verdict(BaseModel):
    reason: str = ""                     # first, so the verdict follows the reasoning
    verdict: Literal["correct", "partial", "wrong"]


JUDGE_PROMPT = """Bạn chấm câu trả lời của một trợ lý tin tức. So sánh CÂU TRẢ LỜI với ĐÁP ÁN ĐÚNG (lấy từ bài báo).
Chỉ xét những gì CÂU TRẢ LỜI thực sự nói ra; không tự suy luận thay cho nó.
- correct: câu trả lời nêu rõ thông tin của đáp án (diễn đạt khác vẫn được), không mâu thuẫn.
- partial: đúng một phần hoặc thiếu chi tiết quan trọng.
- wrong: sai, mâu thuẫn, nói không tìm thấy, hoặc không trả lời (ví dụ chỉ đưa danh sách bài, tiêu đề, \
hay chuyên mục).
Trả về JSON: reason (một câu) rồi verdict."""


def judge(llm, model: str, item: EvalItem, prediction: str) -> Verdict:
    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": (
            f"CÂU HỎI: {item.question}\nĐÁP ÁN ĐÚNG: {item.answer}\nBẰNG CHỨNG: {item.evidence}\n\n"
            f"CÂU TRẢ LỜI CẦN CHẤM: {prediction}"
        )},
    ]
    return llm.structured(messages, Verdict, model=model, temperature=0.0, max_tokens=200)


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
        rows.append({
            "id": item.id, "question": item.question, "gold": item.answer, "prediction": text,
            "action": action, "plan": plan, "seconds": time.perf_counter() - started,
            "em": exact_match(text, item.answer), "f1": token_f1(text, item.answer),
            "contains": contains_answer(text, item.answer),
            "gold_in_sources": float(item.article_id in sources),
            "gold_cited": float(item.article_id in cited),
        })
        if n % 10 == 0:
            print(f"  answered {n}/{len(items)}", flush=True)

    if use_judge and settings.evaluation.judge_model:
        model = settings.model_for(settings.evaluation.judge_model)
        for row, item in zip(rows, items):
            try:
                verdict = judge(assistant.llm, model, item, row["prediction"])
                row["judge"], row["judge_reason"] = verdict.verdict, verdict.reason
            except Exception as exc:
                row["judge"], row["judge_reason"] = "error", str(exc)

    metrics = {key: _mean([r[key] for r in rows]) for key in ("em", "f1", "contains", "gold_in_sources", "gold_cited")}
    metrics["routed_to_answer"] = _mean([float(r["action"] == "answer") for r in rows])
    metrics["seconds_per_question"] = _mean([r["seconds"] for r in rows])
    judged = [r["judge"] for r in rows if r.get("judge") in {"correct", "partial", "wrong"}]
    if judged:
        metrics["judge_correct"] = judged.count("correct") / len(judged)
        metrics["judge_correct_or_partial"] = (judged.count("correct") + judged.count("partial")) / len(judged)
    print("  QA " + " ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
    return {"metrics": metrics, "per_item": rows}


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
    report: dict[str, Any] = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "items": len(items),
        "verified_items": sum(1 for i in items if i.verified == 1),
        "settings": {
            "embedding": settings.embedding.model, "reranker": settings.reranker.model,
            "llm": settings.llm.model, "judge": settings.evaluation.judge_model,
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


def summary_markdown(report: dict[str, Any]) -> str:
    s = report["settings"]
    lines = [
        "# QA / retrieval evaluation", "",
        f"- Items: {report['items']} ({report['verified_items']} verified by the team)",
        f"- Embedding `{s['embedding']}`, reranker `{s['reranker']}`, LLM `{s['llm']}`, judge `{s['judge']}`", "",
    ]
    if "retrieval" in report:
        systems = report["retrieval"]
        keys = list(next(iter(systems.values()))["metrics"])
        lines += ["## Retrieval (article level unless noted)", "", "| System | " + " | ".join(keys) + " |",
                  "|---|" + "---|" * len(keys)]
        for name, data in systems.items():
            lines.append(f"| {name} | " + " | ".join(f"{data['metrics'][k]:.3f}" for k in keys) + " |")
        lines.append("")
    if "qa" in report:
        lines += ["## Question answering (whole chatbot)", "", "| Metric | Value |", "|---|---|"]
        lines += [f"| {k} | {v:.3f} |" for k, v in report["qa"]["metrics"].items()]
    return "\n".join(lines) + "\n"
