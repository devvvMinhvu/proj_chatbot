"""Command line entry points (the Colab notebook calls the same functions).

    python -m newsbot.cli info                       # resolved settings and data paths
    python -m newsbot.cli setup                      # start Ollama, pull the chat/eval models
    python -m newsbot.cli build-index [--force]
    python -m newsbot.cli train-classifier
    python -m newsbot.cli draft-evalset [--n 300]
    python -m newsbot.cli draft-routeset [--n 400]   # labeled messages for the router
    python -m newsbot.cli train-router               # also run by build-index when the routing set exists
    python -m newsbot.cli evaluate-router [--limit N] [--systems hybrid,classifier,chat_vote,llm]
    python -m newsbot.cli evaluate [--limit N] [--skip-qa] [--skip-retrieval]
    python -m newsbot.cli ask "Giá vàng hôm nay thế nào?"
    python -m newsbot.cli chat                       # terminal chat
    python -m newsbot.cli summarization-benchmark -- --limit 200 --systems lead,textrank,vit5,llm
"""

from __future__ import annotations

import argparse
import json
import sys


def _corpus_and_index(build: bool = False):
    from newsbot.corpus import Corpus
    from newsbot.index import IndexFiles, build_index

    corpus = Corpus.load()
    if build:
        build_index(corpus=corpus)
    return corpus, IndexFiles.load(corpus=corpus)


def cmd_info(_args) -> None:
    from newsbot.config import get_settings

    s = get_settings()
    print(json.dumps(s.model_dump(), ensure_ascii=False, indent=2))
    print("articles file:", s.paths.articles_path, "exists" if s.paths.articles_path.exists() else "MISSING")
    print("index dir:   ", s.paths.index)


def cmd_setup(args) -> None:
    from newsbot.config import get_settings
    from newsbot.runtime import pull_models, start_ollama

    s = get_settings()
    print("Ollama at", start_ollama())
    models = [s.llm.model]
    if args.eval_models:
        models += [s.model_for(s.eval_set.generator_model), s.model_for(s.evaluation.judge_model),
                   s.model_for(s.route_set.generator_model), s.model_for(s.route_set.labeler_model)]
        models = list(dict.fromkeys(models))
    pull_models(*models)


def cmd_build_index(args) -> None:
    from newsbot.config import get_settings
    from newsbot.index import build_index

    build_index(force=args.force)
    s = get_settings()
    if any((s.paths.eval / f).exists() for f in (s.route_set.draft_file, s.route_set.dialog_draft_file)):
        cmd_train_router(args)


def cmd_draft_routeset(args) -> None:
    from newsbot.corpus import Corpus

    if args.dialog:
        from newsbot.eval.route_dialog import draft as draft_dialog

        draft_dialog(Corpus.load(), conversations=args.conversations, pairs=args.pairs)
        return
    from newsbot.eval.route_set import draft

    draft(Corpus.load(), n=args.n)


def cmd_train_router(_args) -> None:
    from newsbot.config import get_settings
    from newsbot.corpus import Corpus
    from newsbot.eval.route_set import load_items
    from newsbot.router import train
    from newsbot.slots import SlotReader

    s = get_settings()
    corpus = Corpus.load()
    train(load_items(s), SlotReader(s, corpus.sources(), corpus.categories()), s)


def cmd_evaluate_router(args) -> None:
    from newsbot.eval.route_eval import SYSTEMS, run

    systems = tuple(x.strip() for x in args.systems.split(",") if x.strip()) if args.systems else SYSTEMS
    run(limit=args.limit, systems=systems)


def cmd_train_classifier(_args) -> None:
    from newsbot.classify import train

    corpus, index = _corpus_and_index()
    train(corpus, index)


def cmd_draft_evalset(args) -> None:
    from newsbot.eval.qa_set import draft
    from newsbot.models import release_gpu

    corpus, index = _corpus_and_index()
    release_gpu()
    draft(corpus, index, n=args.n)


def cmd_evaluate(args) -> None:
    from newsbot.eval.run import run

    run(limit=args.limit, skip_qa=args.skip_qa, skip_retrieval=args.skip_retrieval)


def cmd_ask(args) -> None:
    from newsbot.assistant import Assistant, State

    bot, state = Assistant(), State()
    for message in args.messages:
        print(f"\n> {message}")
        reply = bot.respond(message, state)
        print("plan:", {k: v for k, v in (reply.plan or {}).items() if v not in (None, [], "", False)})
        for piece in reply.chunks():
            print(piece, end="", flush=True)
        print()
        for i, a in enumerate(reply.articles[:10], 1):
            print(f"  {i}. {a['title']} — {a.get('source_label', '')} {a.get('published_display', '')}")
        bot.finish(message, reply, state)
        for question in bot.followups(message, reply, state):
            print(f"  ↳ {question}")


def cmd_chat(_args) -> None:
    from newsbot.assistant import Assistant, State

    bot, state = Assistant(), State()
    print("Gõ câu hỏi (Ctrl+C để thoát).")
    while True:
        try:
            message = input("\nBạn: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not message:
            continue
        reply = bot.respond(message, state)
        print("Trợ lý: ", end="")
        for piece in reply.chunks():
            print(piece, end="", flush=True)
        print()
        for i, a in enumerate(reply.articles[:10], 1):
            print(f"  {i}. {a['title']} — {a.get('source_label', '')} {a.get('published_display', '')}")
        bot.finish(message, reply, state)
        for question in bot.followups(message, reply, state):
            print(f"  ↳ {question}")


def cmd_summarization_benchmark(args) -> None:
    from newsbot.eval.summarization_benchmark import main

    raise SystemExit(main(args.rest))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="newsbot", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info").set_defaults(func=cmd_info)
    p = sub.add_parser("setup")
    p.add_argument("--eval-models", action="store_true", help="also pull the eval-set generator and judge models")
    p.set_defaults(func=cmd_setup)
    p = sub.add_parser("build-index")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_build_index)
    sub.add_parser("train-classifier").set_defaults(func=cmd_train_classifier)
    p = sub.add_parser("draft-evalset")
    p.add_argument("--n", type=int, default=None)
    p.set_defaults(func=cmd_draft_evalset)
    p = sub.add_parser("draft-routeset")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--dialog", action="store_true", help="conversations and contrast pairs instead of single messages")
    p.add_argument("--conversations", type=int, default=None)
    p.add_argument("--pairs", type=int, default=None)
    p.set_defaults(func=cmd_draft_routeset)
    sub.add_parser("train-router").set_defaults(func=cmd_train_router)
    p = sub.add_parser("evaluate-router")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--systems", default="")
    p.set_defaults(func=cmd_evaluate_router)
    p = sub.add_parser("evaluate")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--skip-qa", action="store_true")
    p.add_argument("--skip-retrieval", action="store_true")
    p.set_defaults(func=cmd_evaluate)
    p = sub.add_parser("ask")
    p.add_argument("messages", nargs="+", help="one or more messages, sent in order as one conversation")
    p.set_defaults(func=cmd_ask)
    sub.add_parser("chat").set_defaults(func=cmd_chat)
    p = sub.add_parser("summarization-benchmark")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_summarization_benchmark)
    args = parser.parse_args(argv)
    if getattr(args, "rest", None) and args.rest[:1] == ["--"]:
        args.rest = args.rest[1:]
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
