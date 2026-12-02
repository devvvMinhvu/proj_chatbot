"""Tests for the hybrid router: rules, votes, training, the routing set and its evaluation. No model is downloaded."""

from __future__ import annotations

from datetime import date
import hashlib
import json
import tempfile
from pathlib import Path
import unittest
import unittest.mock

import numpy as np

from newsbot.config import get_settings, load_settings
from newsbot.llm import option_probs
from newsbot.router import LABELS, Context, HybridRouter, combine, narrows_previous, train
from newsbot.slots import SlotReader

SOURCES = ["tienphong", "tuoitre", "vnexpress"]
CATEGORIES = ["economy", "entertainment", "news", "sports", "tech"]
TODAY = date(2026, 12, 3)   # a Thursday


def reader(settings=None) -> SlotReader:
    return SlotReader(settings or get_settings(), SOURCES, CATEGORIES)


class HashEmbedder:
    """Bag of syllables hashed into 64 dimensions, normalised."""

    def encode_queries(self, texts):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


class FakeVoteLLM:
    def __init__(self, letter_probs=None, rewrite=""):
        self.letter_probs = letter_probs or {}
        self.rewrite = rewrite
        self.calls = []

    def choose(self, messages, options, **kwargs):
        self.calls.append(messages)
        return dict(self.letter_probs)

    def complete(self, messages, **kwargs):
        return self.rewrite


def letters(**probs):
    from newsbot.router import LETTERS

    return {LETTERS[LABELS.index(k)]: v for k, v in probs.items()}


class SlotTests(unittest.TestCase):
    def read(self, message, n_items=10):
        return reader().read(message, today=TODAY, n_items=n_items)

    def test_publisher_from_data_with_or_without_diacritics(self):
        self.assertEqual(self.read("chỉ lấy báo Tuổi Trẻ thôi").sources, ["tuoitre"])
        self.assertEqual(self.read("tin tuoi tre hom nay").sources, ["tuoitre"])
        self.assertEqual(self.read("tin mới trừ VnExpress").exclude_sources, ["vnexpress"])

    def test_category_needs_a_cue_word(self):
        self.assertEqual(self.read("tin thể thao tuần trước").categories, ["sports"])
        self.assertEqual(self.read("Giải thích tác động kinh tế của giá vàng").categories, [])

    def test_time_phrases(self):
        s = self.read("tin tuần trước")
        self.assertEqual((s.date_from, s.date_to), ("2026-11-23", "2026-11-29"))
        s = self.read("tin 3 ngày qua về bão")
        self.assertEqual((s.date_from, s.date_to, s.article_refs), ("2026-11-30", "2026-12-03", []))
        self.assertEqual(self.read("hôm qua có gì").date_from, "2026-12-02")

    def test_article_references_and_negation(self):
        self.assertEqual(self.read("so sánh bài 1 và bài 2").article_refs, [1, 2])
        self.assertEqual(self.read("so sánh bài 1, 2 và 4").article_refs, [1, 2, 4])
        self.assertEqual(self.read("không phải bài 2, bài 3 cơ").article_refs, [3])
        self.assertEqual(self.read("bài cuối", n_items=7).article_refs, [7])
        self.assertTrue(self.read("tóm tắt bài này").use_open_article)

    def test_counts_are_not_references(self):
        s = self.read("cho mình 5 bài kinh tế mới nhất")
        self.assertEqual((s.count, s.article_refs, s.categories), (5, [], ["economy"]))
        self.assertEqual(self.read("tóm tắt bài 2 trong 3 câu").summary_sentences, 3)
        self.assertIsNone(self.read("gợi ý vài bài cho tôi").count)

    def test_masked_text_hides_details_and_topic_ignores_filler(self):
        s = self.read("tin thể thao tuần trước của báo Tuổi Trẻ")
        self.assertNotIn("Tuổi", s.masked)
        self.assertEqual(s.topic, "")
        self.assertEqual(self.read("tin mới nhất về giá vàng").topic, "giá vàng")

    def test_aliases_from_settings(self):
        settings = load_settings(environ={"NEWSBOT__data__source_aliases": "{vnexpress: [vne]}"})
        self.assertEqual(reader(settings).read("tin vne", today=TODAY).sources, ["vnexpress"])


class VoteTests(unittest.TestCase):
    def test_option_probs_normalises_and_strips_tokens(self):
        probs = option_probs([(" A", np.log(0.6)), ("B.", np.log(0.2)), ("**", np.log(0.2))], "A", ["A", "B", "C"])
        self.assertAlmostEqual(probs["A"], 0.75)
        self.assertAlmostEqual(probs["C"], 0.0)
        self.assertEqual(option_probs([], "B", ["A", "B"]), {"B": 1.0})
        self.assertEqual(option_probs([], "xyz", ["A", "B"]), {})

    def test_combine(self):
        s = get_settings()
        self.assertEqual(combine({"answer": 0.6}, {"answer": 0.5}, s)[0], "answer")
        self.assertEqual(combine({"answer": 0.9, "chat": 0.1}, {"chat": 0.6, "answer": 0.4}, s)[0], "answer")
        action, _, how = combine({"answer": 0.4, "chat": 0.35}, {"chat": 0.4, "answer": 0.38}, s)
        self.assertIsNone(action)              # neither sure, the mix below min_confidence
        self.assertEqual(combine({}, {"chat": 0.9}, s)[2], "chat model only")
        self.assertEqual(combine({}, {}, s)[0], None)

    def test_narrowing_needs_a_previous_list_and_no_topic(self):
        r = reader()
        slots = r.read("chỉ lấy báo Tuổi Trẻ thôi", today=TODAY, n_items=10)
        self.assertTrue(narrows_previous(slots, Context(True, False, "search")))
        self.assertFalse(narrows_previous(slots, Context(True, False, "answer")))
        topic = r.read("tin Tuổi Trẻ về bão", today=TODAY, n_items=10)
        self.assertFalse(narrows_previous(topic, Context(True, False, "search")))
        # a category is a new subject unless a refine cue says otherwise
        sport = r.read("tin the thao tuan nay", today=TODAY, n_items=10)
        self.assertFalse(narrows_previous(sport, Context(True, False, "recommend")))
        only = r.read("chỉ lấy tin thể thao thôi", today=TODAY, n_items=10)
        self.assertTrue(narrows_previous(only, Context(True, False, "recommend")))
        week = r.read("tuần trước thì sao", today=TODAY, n_items=10)
        self.assertTrue(narrows_previous(week, Context(True, False, "search")))

    def test_rewrite_keeps_message_when_model_answers(self):
        from newsbot.router import clean_rewrite

        message = "còn vụ đó thì sao"
        self.assertEqual(clean_rewrite("Diễn biến mới của vụ cháy chung cư mini", message),
                         "Diễn biến mới của vụ cháy chung cư mini")
        answer = "**Tóm tắt giá vàng mới nhất:** * Giá vàng thế giới giảm còn 4.140 USD/ounce"
        self.assertEqual(clean_rewrite(answer, message), message)
        self.assertEqual(clean_rewrite("Giá vàng hôm nay\n- 4.140 USD", message), message)
        self.assertEqual(clean_rewrite(" ".join(["từ"] * 40), message), message)

    def test_refers_back(self):
        r = reader()
        self.assertTrue(r.refers_back("còn vụ đó thì sao"))
        self.assertTrue(r.refers_back("ong ay noi gi"))
        self.assertFalse(r.refers_back("Dạo này giá vàng thế nào?"))


class RouteTests(unittest.TestCase):
    def router(self, llm):
        return HybridRouter(get_settings(), reader(), lambda: llm, embedder_getter=HashEmbedder)

    def route(self, router, message, last_plan=None, n_items=10, history=()):
        router.__dict__["bundle"] = None            # no trained classifier: the chat-model vote decides
        return router.route(message, today=TODAY, n_items=n_items, has_open=False, last_plan=last_plan,
                            history=list(history))

    def test_narrowing_keeps_previous_action_and_query_and_swaps_publisher(self):
        llm = FakeVoteLLM()
        plan, info = self.route(self.router(llm), "chỉ lấy báo Tuổi Trẻ thôi",
                                {"action": "search", "query": "giá vàng", "sources": ["vnexpress"], "count": 5})
        self.assertEqual((plan["action"], plan["query"], plan["sources"], plan["count"]),
                         ("search", "giá vàng", ["tuoitre"], 5))
        self.assertEqual(llm.calls, [])               # decided by the rule, no model call

    def test_new_topic_drops_old_filters(self):
        llm = FakeVoteLLM(letters(answer=0.9, search=0.1), rewrite="Đội tuyển Việt Nam gần đây thi đấu thế nào?")
        plan, info = self.route(self.router(llm), "Đội tuyển Việt Nam gần đây thi đấu thế nào?",
                                {"action": "search", "query": "giá vàng", "sources": ["tuoitre"], "date_from": "2026-12-03"},
                                history=[{"role": "user", "content": "giá vàng"}])
        self.assertEqual((plan["action"], plan["sources"], plan["date_from"]), ("answer", [], None))

    def test_unsure_vote_asks(self):
        plan, info = self.route(self.router(FakeVoteLLM(letters(chat=0.3, classify=0.25, answer=0.25, search=0.2))),
                                "Phân loại bài số 2")
        self.assertEqual(plan["action"], "clarify")
        self.assertIn("hay", plan["reply"])

    def test_latest_without_topic_has_no_query(self):
        plan, _ = self.route(self.router(FakeVoteLLM(letters(latest=0.95))), "tin mới nhất hôm nay", n_items=0)
        self.assertEqual((plan["action"], plan["query"], plan["date_from"]), ("latest", "", "2026-12-03"))

    def test_vote_failure_falls_back_to_asking(self):
        class Broken(FakeVoteLLM):
            def choose(self, *a, **k):
                raise RuntimeError("server down")

        plan, info = self.route(self.router(Broken()), "Cảm ơn nhé!")
        self.assertEqual((plan["action"], info["decided"]), ("clarify", "no vote"))


def routing_items():
    from newsbot.eval.route_set import RouteItem

    rows = [("tóm tắt bài 2 giúp mình", "summarize", True), ("tom tat bai 1", "summarize", True),
            ("tóm lại bài đầu tiên", "summarize", True), ("cảm ơn bạn nhiều", "chat", False),
            ("chào bạn", "chat", False), ("cảm ơn nha", "chat", False),
            ("giá vàng hôm nay bao nhiêu", "answer", False), ("ai thắng trận chung kết", "answer", False),
            ("lãi suất tăng bao nhiêu", "answer", False)]
    items = [RouteItem(id=f"rt{n:04d}", message=m, action=a, has_list=l, topic=f"t{n}", article_id=f"a{n}")
             for n, (m, a, l) in enumerate(rows)]
    items.append(RouteItem(id="rt0100", message="tóm tắt bài 3", action="summarize", has_list=True, split="test"))
    return items


class TrainingTests(unittest.TestCase):
    def test_train_then_route_with_classifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = load_settings(environ={"NEWSBOT__paths__data_root": tmp, "NEWSBOT__router__c_grid": "[1, 4]"})
            metrics = train(routing_items(), reader(settings), settings, embedder=HashEmbedder(), today=TODAY)
            self.assertIn("test", metrics)
            self.assertTrue((Path(tmp) / "models" / "router.joblib").exists())
            router = HybridRouter(settings, reader(settings), lambda: FakeVoteLLM(), embedder_getter=HashEmbedder)
            slots = router.reader.read("tóm tắt bài 4", today=TODAY, n_items=10)
            probs, vector = router.classifier_vote(slots, Context(True, False, ""))
            self.assertEqual(max(probs, key=probs.get), "summarize")
            examples = router.examples(vector, 3)
            self.assertEqual(len(examples), 3)
            self.assertEqual(examples[-1][1], "summarize")     # the most similar example is last


class RouteSetTests(unittest.TestCase):
    def test_splits_keep_topics_together_and_dedupe(self):
        from newsbot.eval.route_set import RouteItem, assign_splits, dedupe

        items = [RouteItem(id="", message=f"tin số {n % 4} về chủ đề", action=LABELS[n % 3], article_id=f"a{n % 5}")
                 for n in range(20)]
        assign_splits(items, 0.4, 1)
        for article in {i.article_id for i in items}:
            self.assertEqual(len({i.split for i in items if i.article_id == article}), 1)
        kept = dedupe(items, get_settings(), embedder=HashEmbedder())
        self.assertEqual(len(kept), 4)                       # four distinct messages

    def test_load_items_applies_review_and_real_messages(self):
        from dataclasses import asdict

        from newsbot.eval.route_set import RouteItem, load_items, write_review_sheet

        with tempfile.TemporaryDirectory() as tmp:
            settings = load_settings(environ={"NEWSBOT__paths__data_root": tmp})
            eval_dir = Path(tmp) / "eval"
            eval_dir.mkdir()
            items = [RouteItem(id="rt0001", message="cảm ơn", action="chat", labeler_action="chat", agree=True),
                     RouteItem(id="rt0002", message="bài 2 là gì", action="answer", labeler_action="summarize", agree=False)]
            (eval_dir / "route_draft.jsonl").write_text("\n".join(json.dumps(asdict(i), ensure_ascii=False) for i in items),
                                                        encoding="utf-8")
            write_review_sheet(items, eval_dir / "route_review.csv")
            self.assertEqual([i.id for i in load_items(settings)], ["rt0001"])     # unreviewed: agreement only
            sheet = (eval_dir / "route_review.csv").read_text(encoding="utf-8-sig").splitlines()
            self.assertTrue(sheet[1].startswith("rt0002"))                          # disagreements first
            sheet = [line.replace("rt0002,,", "rt0002,1,", 1) for line in sheet]
            sheet = [line.replace(",0,,", ",0,summarize,", 1) if line.startswith("rt0002") else line for line in sheet]
            (eval_dir / "route_review.csv").write_text("\n".join(sheet), encoding="utf-8-sig")
            (eval_dir / "route_real.csv").write_text("message,action,has_list\nbai 1 noi gi,summarize,1\n", encoding="utf-8")
            loaded = load_items(settings)
            self.assertEqual([(i.id, i.action) for i in loaded], [("rt0002", "summarize"), ("real0001", "summarize")])
            self.assertEqual((loaded[1].split, loaded[1].has_list), ("test", True))


class RouteEvalTests(unittest.TestCase):
    def test_summary_scores_systems_and_counts_asking_as_wrong(self):
        from newsbot.eval.route_eval import summarize, summary_markdown

        rows = [{"gold": "chat", "hybrid": "chat", "llm": "answer", "kind": "request", "style": "s1", "ms_hybrid": 10},
                {"gold": "answer", "hybrid": "clarify", "llm": "answer", "kind": "request", "style": "s1", "ms_hybrid": 30}]
        metrics = summarize(rows, ("hybrid", "llm"))
        self.assertEqual(metrics["hybrid"]["accuracy"]["mean"], 0.5)
        self.assertEqual(metrics["hybrid"]["asks"], 0.5)
        self.assertEqual(metrics["hybrid"]["ms_per_message"], 20)
        self.assertEqual(metrics["llm"]["accuracy"]["mean"], 0.5)
        text = summary_markdown({"items": 2, "verified_items": 0, "chat_model": "m", "embedding_model": "e",
                                 "metrics": metrics})
        self.assertIn("Unreviewed", text)
        self.assertIn("| hybrid |", text)


class FakeWriterLLM:
    """Writes numbered turns and contrast pairs, labels with a fixed action; counts calls."""

    def __init__(self, label="chat"):
        self.label = label
        self.calls = 0

    def structured(self, messages, schema, **kwargs):
        self.calls += 1
        fields = schema.model_fields
        if "pairs" in fields:
            return schema(pairs=[{"a": f"tin a {self.calls} {j}", "b": f"tin b {self.calls} {j}"} for j in range(3)])
        if "messages" in fields:
            n = int(messages[-1]["content"].split("Viết đúng ")[1].split()[0])
            return schema(messages=[f"lượt {k} của hội thoại {self.calls}" for k in range(1, n + 1)])
        return schema(reason="", action=self.label)


class DialogSetTests(unittest.TestCase):
    def test_plans_follow_the_screen_and_stay_balanced(self):
        import random

        from newsbot.eval.route_dialog import plan_conversation
        from newsbot.router import LIST_ACTIONS

        rng, counts = random.Random(0), {}
        for _ in range(200):
            steps = plan_conversation(rng, counts, rng.randint(4, 8), ["c1", "c2"], 0.5)
            for s in steps:
                if s["action"] in ("summarize", "show_article", "similar"):
                    self.assertTrue(s["has_list"] or s["has_open"])
                if s["action"] == "compare":
                    self.assertTrue(s["has_list"])
                if s["kind"] == "narrows_list":
                    self.assertEqual(s["action"], s["last_action"])
                    self.assertIn(s["action"], LIST_ACTIONS)
        self.assertEqual(set(counts), set(LABELS))
        self.assertLess(max(counts.values()) / min(counts.values()), 2.5)

    def test_draft_resumes_labels_and_loads_with_the_first_set(self):
        from newsbot.eval import route_dialog
        from newsbot.eval.route_set import load_items
        from tests.test_newsbot import make_corpus

        with tempfile.TemporaryDirectory() as tmp:
            settings = load_settings(environ={"NEWSBOT__paths__data_root": tmp})
            settings.paths.eval.mkdir(parents=True)
            corpus = make_corpus()
            llm = FakeWriterLLM()
            convs = route_dialog.draft_conversations(corpus, settings, llm, "gen", 3)
            calls = llm.calls
            again = route_dialog.draft_conversations(corpus, settings, llm, "gen", 3)   # resumed from progress
            self.assertEqual(llm.calls, calls)
            self.assertEqual([(i.id, i.message) for i in convs], [(i.id, i.message) for i in again])
            first = [i for i in convs if i.turn == 1]
            self.assertEqual(len(first), 3)
            self.assertTrue(all(not i.history for i in first))
            later = next(i for i in convs if i.turn == 3)
            self.assertEqual(len(later.history), 4)                                 # two user + two assistant turns
            pairs = route_dialog.draft_pairs(corpus, settings, llm, "gen", 6)
            self.assertEqual(len(pairs), 12)
            self.assertEqual({len([p for p in pairs if p.group == g]) for g in {p.group for p in pairs}}, {2})
            route_dialog.label(convs + pairs, settings, llm, "lab")
            self.assertTrue(all(i.labeler_action == "chat" for i in convs + pairs))

            # whole draft: files written, progress removed, conversations kept in one split
            with unittest.mock.patch("newsbot.llm.get_llm", return_value=FakeWriterLLM()), \
                 unittest.mock.patch("newsbot.runtime.unload_ollama_models"), \
                 unittest.mock.patch("newsbot.models.get_embedder", return_value=HashEmbedder()):
                route_dialog.draft(corpus, settings, conversations=4, pairs=6)
            stats = json.loads((settings.paths.eval / "route_dialog_stats.json").read_text(encoding="utf-8"))
            self.assertEqual(stats["conversations"], 4)
            self.assertFalse(list(settings.paths.eval.glob("*.partial.jsonl")))
            loaded = load_items(settings, checked_only=False)
            for group in {i.group for i in loaded}:
                self.assertEqual(len({i.split for i in loaded if i.group == group}), 1)
            self.assertIn("earlier_turns", (settings.paths.eval / "route_dialog_review.csv").read_text(encoding="utf-8-sig"))

    def test_pair_and_conversation_scores(self):
        from newsbot.eval.route_eval import summarize, summary_markdown

        def row(group, gold, pred, kind, turn=0, challenge=""):
            return {"gold": gold, "hybrid": pred, "kind": kind, "style": "", "group": group, "turn": turn,
                    "challenge": challenge}

        rows = [row("ct1", "summarize", "summarize", "contrast"), row("ct1", "answer", "summarize", "contrast"),
                row("ct2", "search", "search", "contrast"), row("ct2", "latest", "latest", "contrast"),
                row("dg1", "search", "search", "conversation", 1), row("dg1", "summarize", "summarize", "conversation", 2, "x"),
                row("dg2", "chat", "chat", "conversation", 1), row("dg2", "compare", "answer", "conversation", 4, "x")]
        metrics = summarize(rows, ("hybrid",))["hybrid"]
        self.assertEqual(metrics["pair_consistency"]["mean"], 0.5)
        self.assertEqual(metrics["conversation_success"]["mean"], 0.5)
        self.assertEqual(metrics["by_challenge"]["x"]["mean"], 0.5)
        self.assertEqual(metrics["by_turn"]["4+"]["mean"], 0.0)
        text = summary_markdown({"items": 8, "verified_items": 0, "chat_model": "m", "embedding_model": "e",
                                 "metrics": {"hybrid": metrics}})
        self.assertIn("Contrast pairs right on both sides", text)


if __name__ == "__main__":
    unittest.main()
