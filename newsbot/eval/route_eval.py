"""Routing accuracy on the test split of the routing set (topics unseen in training).

Systems compared on the same messages:

* ``hybrid``      the router in use: rules, then the two votes combined (asking counts as wrong)
* ``classifier``  the embedding classifier alone
* ``chat_vote``   the chat model's one-letter vote alone
* ``llm``         the original router: the chat model fills a JSON plan

Reported with 95% bootstrap intervals, by kind of message (plain request, refers to the list,
narrows the list, conversation turn, contrast pair, real), by writing style or persona, by challenge
and by turn, plus whole contrast pairs right, whole conversations right, and a confusion matrix for
``hybrid``.

    python -m newsbot.cli evaluate-router [--limit N] [--systems hybrid,llm]
"""

from __future__ import annotations

from datetime import datetime
import json
import time
from typing import Any

from newsbot.config import Settings, get_settings
from newsbot.eval.route_set import RouteItem, load_items
from newsbot.router import LABELS, Context, combine, narrows_previous

SYSTEMS = ("hybrid", "classifier", "chat_vote", "llm")


def _ci(values: list[float]) -> dict[str, float]:
    from newsbot.eval.run import bootstrap_ci

    low, high = bootstrap_ci(values)
    return {"mean": sum(values) / len(values) if values else 0.0, "low": low, "high": high, "n": len(values)}


def _state_for(item: RouteItem, assistant):
    from newsbot.assistant import State

    state = State()
    ids = assistant.corpus.df["id"].tolist()
    if item.has_list:
        state.items = ids[:10]
    if item.has_open:
        state.open_article = ids[0]
    if item.last_action:
        state.last_plan = {"action": item.last_action, "query": item.topic}
    state.history = [dict(t) for t in item.history]
    return state


def route_one(assistant, item: RouteItem, systems: tuple[str, ...]) -> dict[str, Any]:
    router = assistant.router
    state = _state_for(item, assistant)
    row: dict[str, Any] = {"id": item.id, "message": item.message, "gold": item.action, "kind": item.kind,
                           "style": item.style, "challenge": item.challenge, "group": item.group, "turn": item.turn}
    previous = next((t["content"] for t in reversed(item.history) if t["role"] == "user"), "")
    today = assistant.anchor_date()
    if {"hybrid", "classifier", "chat_vote"} & set(systems):
        start = time.perf_counter()
        slots = router.reader.read(item.message, today=today, n_items=len(state.items))
        ctx = Context(bool(state.items), bool(state.open_article), item.last_action)
        p_clf, vector = router.classifier_vote(slots, ctx)
        p_llm = router.llm_vote(item.message, ctx, router.examples(vector, assistant.settings.router.fewshot_examples),
                                previous)
        if narrows_previous(slots, ctx):
            hybrid, decided = ctx.last_action, "rule"
        else:
            action, _, decided = combine(p_clf, p_llm, assistant.settings)
            hybrid = action or "clarify"
        row["ms_hybrid"] = (time.perf_counter() - start) * 1000
        row.update({"hybrid": hybrid, "decided": decided,
                    "classifier": max(p_clf, key=p_clf.get) if p_clf else "",
                    "chat_vote": max(p_llm, key=p_llm.get) if p_llm else ""})
    if "llm" in systems:
        start = time.perf_counter()
        method = assistant.settings.router.method
        assistant.settings.router.method = "llm"
        try:
            plan = assistant.check_plan(assistant.plan(item.message, state), item.message, state)
            row["llm"] = plan.action
        except Exception as exc:
            row["llm"] = f"error: {exc}"[:80]
        finally:
            assistant.settings.router.method = method
        row["ms_llm"] = (time.perf_counter() - start) * 1000
    return row


def _turn_bucket(row: dict[str, Any]) -> str:
    turn = int(row.get("turn") or 0)
    return "" if not turn else "1" if turn == 1 else "2-3" if turn <= 3 else "4+"


def _grouped(rows: list[dict[str, Any]], system: str) -> dict[str, Any]:
    """Contrast pairs right on both sides; conversations right on every turn in the test set."""
    out: dict[str, Any] = {}
    for kind, name in (("contrast", "pair_consistency"), ("conversation", "conversation_success")):
        groups: dict[str, list[bool]] = {}
        for r in rows:
            if r.get("group") and (r["kind"] == kind or (kind == "conversation" and r["kind"] == "narrows_list"
                                                         and str(r["group"]).startswith("dg"))):
                groups.setdefault(r["group"], []).append(r[system] == r["gold"])
        whole = [float(all(v)) for v in groups.values() if len(v) >= 2]
        if whole:
            out[name] = _ci(whole)
    return out


def summarize(rows: list[dict[str, Any]], systems: tuple[str, ...]) -> dict[str, Any]:
    from sklearn.metrics import f1_score

    out: dict[str, Any] = {}
    for system in systems:
        if not rows or system not in rows[0]:
            continue
        hits = [float(r[system] == r["gold"]) for r in rows]
        out[system] = {
            "accuracy": _ci(hits),
            "macro_f1": float(f1_score([r["gold"] for r in rows], [r[system] for r in rows], labels=LABELS,
                                       average="macro", zero_division=0)),
            "asks": sum(r[system] == "clarify" for r in rows) / len(rows),
            "by_kind": {k: _ci([float(r[system] == r["gold"]) for r in rows if r["kind"] == k])
                        for k in sorted({r["kind"] for r in rows})},
            "by_style": {s: _ci([float(r[system] == r["gold"]) for r in rows if r["style"] == s])
                         for s in sorted({r["style"] for r in rows if r["style"]})},
            "recall_by_action": {a: _ci([float(r[system] == a) for r in rows if r["gold"] == a])
                                 for a in LABELS if any(r["gold"] == a for r in rows)},
            "by_challenge": {c: _ci([float(r[system] == r["gold"]) for r in rows if r.get("challenge") == c])
                             for c in sorted({r.get("challenge", "") for r in rows if r.get("kind") != "contrast"} - {""})},
            "by_turn": {t: _ci([float(r[system] == r["gold"]) for r in rows if _turn_bucket(r) == t])
                        for t in ("1", "2-3", "4+") if any(_turn_bucket(r) == t for r in rows)},
            **_grouped(rows, system),
        }
        ms = [r.get(f"ms_{system}") for r in rows if r.get(f"ms_{system}") is not None]
        if ms:
            out[system]["ms_per_message"] = sum(ms) / len(ms)
    if rows and "hybrid" in rows[0]:
        labels = LABELS + ["clarify"]
        out["confusion_hybrid"] = {"labels": labels, "matrix": [
            [sum(r["gold"] == g and r["hybrid"] == p for r in rows) for p in labels] for g in labels]}
    return out


def run(*, limit: int = 0, systems: tuple[str, ...] = SYSTEMS, settings: Settings | None = None) -> dict[str, Any]:
    from newsbot.assistant import Assistant

    settings = settings or get_settings()
    items = [i for i in load_items(settings) if i.split == "test"]
    if limit:
        items = items[:limit]
    if not items:
        raise ValueError("No test items in the routing set.")
    assistant = Assistant(settings)
    rows = []
    for n, item in enumerate(items, 1):
        rows.append(route_one(assistant, item, systems))
        if n % 25 == 0:
            print(f"  routed {n}/{len(items)}", flush=True)
    report = {
        "created": datetime.now().isoformat(timespec="seconds"), "items": len(rows),
        "verified_items": sum(i.verified == 1 for i in items), "chat_model": settings.llm.model,
        "embedding_model": settings.embedding.model, "metrics": summarize(rows, systems), "rows": rows,
    }
    out = settings.paths.reports / f"route-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(summary_markdown(report), encoding="utf-8")
    print(summary_markdown(report))
    return report


def _cell(m: dict[str, float]) -> str:
    return f"{m['mean']:.3f} [{m['low']:.2f}–{m['high']:.2f}] (n={m['n']})" if m.get("n") else "–"


def summary_markdown(report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    systems = [s for s in SYSTEMS if s in metrics]
    lines = [
        "# Routing evaluation", "",
        f"- Test messages: {report['items']} (topics unseen in training; {report['verified_items']} verified by the team)",
        f"- Chat model `{report['chat_model']}`, embedding `{report['embedding_model']}`",
        "- Accuracy with 95% bootstrap intervals; for `hybrid`, asking the user counts as wrong.", "",
    ]
    if not report["verified_items"]:
        lines += ["> Unreviewed: labels are where the generator and labeler models agree, not team-checked.", ""]
    lines += ["| System | accuracy | macro-F1 | asks | ms/message |", "|---|---|---|---|---|"]
    for s in systems:
        m = metrics[s]
        ms = f"{m['ms_per_message']:.0f}" if "ms_per_message" in m else "–"
        lines.append(f"| {s} | {_cell(m['accuracy'])} | {m['macro_f1']:.3f} | {m['asks']:.1%} | {ms} |")
    kinds = sorted({k for s in systems for k in metrics[s]["by_kind"]})
    lines += ["", "## By kind of message", "", "| Kind | " + " | ".join(systems) + " |",
              "|---|" + "---|" * len(systems)]
    for k in kinds:
        lines.append(f"| {k} | " + " | ".join(_cell(metrics[s]["by_kind"].get(k, {})) for s in systems) + " |")
    styles = sorted({k for s in systems for k in metrics[s]["by_style"]})
    if styles:
        lines += ["", "## By writing style", "", "| Style | " + " | ".join(systems) + " |",
                  "|---|" + "---|" * len(systems)]
        for k in styles:
            lines.append(f"| {k} | " + " | ".join(_cell(metrics[s]["by_style"].get(k, {})) for s in systems) + " |")
    grouped = [(name, label) for name, label in (("pair_consistency", "Contrast pairs right on both sides"),
                                                  ("conversation_success", "Conversations right on every turn"))
               if any(name in metrics[s] for s in systems)]
    if grouped:
        lines += ["", "## Whole pairs and conversations", "", "| Measure | " + " | ".join(systems) + " |",
                  "|---|" + "---|" * len(systems)]
        for name, label in grouped:
            lines.append(f"| {label} | " + " | ".join(_cell(metrics[s].get(name, {})) for s in systems) + " |")
    for key, title in (("by_turn", "By turn in the conversation"), ("by_challenge", "By challenge")):
        names = [k for k in dict.fromkeys(k for s in systems for k in metrics[s].get(key, {}))]
        if names:
            lines += ["", f"## {title}", "", "| | " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]
            for k in names:
                lines.append(f"| {k} | " + " | ".join(_cell(metrics[s][key].get(k, {})) for s in systems) + " |")
    if "hybrid" in metrics:
        lines += ["", "## Recall by action (hybrid)", "", "| Action | recall |", "|---|---|"]
        for a, m in metrics["hybrid"]["recall_by_action"].items():
            lines.append(f"| {a} | {_cell(m)} |")
    return "\n".join(lines) + "\n"
