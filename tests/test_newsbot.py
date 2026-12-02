"""Unit tests for the newsbot package. No model is downloaded: the embedder and LLM are faked."""

from __future__ import annotations

from datetime import date
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from newsbot.bm25 import BM25Index
from newsbot.config import env_overrides, get_settings, load_settings
from newsbot.corpus import Corpus, Filters
from newsbot.eval.qa_metrics import (
    cited_numbers, contains_answer, exact_match, first_rank, ndcg_at_k, reciprocal_rank, token_f1,
)
from newsbot.eval.qa_set import DraftItem, check_item
from newsbot.retrieval import Retriever, rrf, top_k
from newsbot.text import bigram_overlap, bm25_tokens, chunk_text, fold, overlap_ratio

ARTICLES = [
    {"id": "a1", "source": "vnexpress", "category": "economy", "title": "Giá vàng tăng mạnh",
     "sapo": "Giá vàng miếng SJC tăng 2 triệu đồng mỗi lượng trong phiên sáng nay.",
     "body": "Giá vàng miếng SJC tăng 2 triệu đồng mỗi lượng trong phiên sáng nay.\n\n"
             "Ngân hàng Nhà nước cho biết sẽ tiếp tục đấu thầu vàng. Giới phân tích dự báo giá còn biến động.",
     "url": "https://vnexpress.net/a1", "published_at": "2026-10-20T08:00:00+07:00"},
    {"id": "a2", "source": "tuoitre", "category": "sports", "title": "Đội tuyển Việt Nam thắng Thái Lan",
     "sapo": "Đội tuyển Việt Nam thắng 2-1 trên sân Mỹ Đình.",
     "body": "Đội tuyển Việt Nam thắng 2-1 trên sân Mỹ Đình. Tiến Linh ghi bàn quyết định ở phút 88.",
     "url": "https://tuoitre.vn/a2", "published_at": "2026-10-22T20:00:00+07:00"},
    {"id": "a3", "source": "tienphong", "category": "tech", "title": "Ra mắt mẫu điện thoại mới",
     "sapo": "Một hãng điện thoại công bố mẫu máy mới với pin 6.000 mAh.",
     "body": "Mẫu máy có pin 6.000 mAh và giá bán 8 triệu đồng. Máy lên kệ từ tháng 11.",
     "url": "https://tienphong.vn/a3", "published_at": "2026-10-21T10:00:00+07:00"},
]


class ConfigTests(unittest.TestCase):
    def test_env_overrides_are_nested_and_typed(self):
        self.assertEqual(
            env_overrides({"NEWSBOT__llm__model": "sailor2:8b", "NEWSBOT__retrieval__final_k": "9", "OTHER": "x"}),
            {"llm": {"model": "sailor2:8b"}, "retrieval": {"final_k": 9}},
        )

    def test_load_settings_applies_env_and_variable_defaults(self):
        root = Path(tempfile.gettempdir()) / "nb"
        settings = load_settings(environ={"NEWSBOT__embedding__model": "x/y", "NEWSBOT_DATA_ROOT": str(root)})
        self.assertEqual(settings.embedding.model, "x/y")
        self.assertEqual(settings.paths.index, root / "index")

    def test_extra_yaml_file_overrides_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            extra = Path(tmp) / "a.yaml"
            extra.write_text("llm:\n  model: qwen3:14b\n", encoding="utf-8")
            self.assertEqual(load_settings(extra, environ={}).llm.model, "qwen3:14b")


class TextTests(unittest.TestCase):
    def test_fold_and_tokens(self):
        self.assertEqual(fold("Đà Nẵng"), "da nang")
        self.assertEqual(bm25_tokens("Giá vàng", bigrams=True), ["giá", "vàng", "giá_vàng"])

    def test_chunks_keep_whole_sentences_and_overlap(self):
        text = " ".join(f"Câu số {i} có năm chữ." for i in range(30))
        chunks = chunk_text(text, max_words=20, overlap_sentences=1, min_words=5)
        self.assertGreater(len(chunks), 3)
        for chunk in chunks:
            self.assertTrue(chunk.text.endswith("."))
            self.assertLessEqual(len(chunk.text.split()), 20)
        first_last = chunks[0].text.split(". ")[-1]
        self.assertIn(first_last.rstrip("."), chunks[1].text)

    def test_overlap_ratio(self):
        self.assertEqual(overlap_ratio("2 triệu đồng", "tăng 2 triệu đồng mỗi lượng"), 1.0)


class RankingTests(unittest.TestCase):
    def test_bm25_prefers_matching_document(self):
        docs = [bm25_tokens(t) for t in ("giá vàng tăng", "bóng đá việt nam", "giá xăng giảm")]
        scores = BM25Index.build(docs).scores(bm25_tokens("giá vàng"))
        self.assertEqual(int(np.argmax(scores)), 0)
        self.assertEqual(scores[1], 0.0)

    def test_top_k_respects_allowed_mask(self):
        scores = np.array([0.1, 0.9, 0.5, 0.7])
        self.assertEqual([i for i, _ in top_k(scores, 2)], [1, 3])
        self.assertEqual([i for i, _ in top_k(scores, 2, np.array([True, False, True, False]))], [2, 0])

    def test_rrf_rewards_agreement(self):
        fused = rrf([[1, 2, 3], [2, 1, 4]], k=60)
        self.assertEqual({fused[0][0], fused[1][0]}, {1, 2})
        self.assertEqual(fused[-1][0], 4)


class MetricTests(unittest.TestCase):
    def test_answer_metrics(self):
        self.assertEqual(exact_match("2 triệu đồng [1].", "2 triệu đồng"), 1.0)
        self.assertAlmostEqual(token_f1("tăng 2 triệu đồng", "2 triệu đồng"), 2 * 0.75 * 1 / 1.75)
        self.assertEqual(contains_answer("Giá tăng 2 triệu đồng mỗi lượng [1].", "2 triệu đồng"), 1.0)
        self.assertEqual(cited_numbers("A [1], B [2, 3]."), [1, 2, 3])

    def test_ranking_metrics(self):
        rank = first_rank(["x", "a1", "y"], "a1")
        self.assertEqual(rank, 2)
        self.assertEqual(reciprocal_rank(rank), 0.5)
        self.assertAlmostEqual(ndcg_at_k(rank), 1 / np.log2(3))
        self.assertEqual(reciprocal_rank(None), 0.0)


class EvalItemFilterTests(unittest.TestCase):
    PASSAGE = ARTICLES[0]["body"]

    def check(self, **fields):
        base = {"question": "Sáng nay vàng SJC đắt thêm bao nhiêu?",
                "answer": "2 triệu đồng",
                "evidence": "Giá vàng miếng SJC tăng 2 triệu đồng mỗi lượng trong phiên sáng nay."}
        return check_item(DraftItem(**{**base, **fields}), self.PASSAGE, get_settings())

    def test_good_item_passes(self):
        self.assertIsNone(self.check())

    def test_copied_wording_and_unanswerable_items(self):
        copied = "Giá vàng miếng SJC tăng bao nhiêu triệu đồng mỗi lượng trong phiên sáng nay?"
        self.assertGreater(bigram_overlap(copied, self.PASSAGE), 0.6)
        self.assertEqual(self.check(question=copied), "question copies the passage")
        unanswerable = DraftItem(question="Ngân hàng Nhà nước sẽ đấu thầu bao nhiêu tấn vàng vào tháng tới?")
        self.assertIsNone(check_item(unanswerable, self.PASSAGE, get_settings(), answerable=False))

    def test_bad_items_are_dropped_with_a_reason(self):
        self.assertEqual(self.check(evidence="Một câu không có trong bài."), "evidence not copied from passage")
        self.assertEqual(self.check(answer="5 triệu đồng"), "answer not in evidence")
        self.assertEqual(self.check(question="Theo bài báo, giá vàng tăng bao nhiêu?"), "question depends on the article")
        self.assertEqual(self.check(usable=False), "generator: unusable passage")


def make_corpus() -> Corpus:
    return Corpus.from_records(ARTICLES, get_settings())


class CorpusTests(unittest.TestCase):
    def test_sapo_copy_is_removed_and_filters_work(self):
        corpus = make_corpus()
        self.assertFalse(corpus.get("a1")["body"].startswith("Giá vàng miếng SJC"))
        self.assertEqual([a["article_id"] for a in corpus.latest(limit=3)], ["a2", "a3", "a1"])
        self.assertEqual(corpus.count(Filters(sources=("tuoitre",))), 1)
        self.assertEqual(corpus.count(Filters(exclude_sources=("tuoitre",))), 2)
        self.assertEqual(corpus.count(Filters(date_from=date(2026, 10, 21), date_to=date(2026, 10, 21))), 1)
        self.assertEqual(corpus.date_range(), (date(2026, 10, 20), date(2026, 10, 22)))


class FakeFaiss:
    def __init__(self, vectors):
        self.vectors = vectors

    def search(self, q, k):
        scores = q @ self.vectors.T
        order = np.argsort(-scores[0])[:k]
        return scores[:, order], order[None, :]


class FakeIndex:
    """An index over ``make_corpus()`` with one passage per article and 3-d vectors."""

    def __init__(self, corpus: Corpus) -> None:
        texts = [f"{r['title']}\n{r['body']}" for r in corpus.df.to_dict("records")]
        self.passages = pd.DataFrame({"article_pos": range(len(texts)), "article_id": corpus.df["id"],
                                      "chunk_id": 0, "text": corpus.df["body"]})
        self.article_pos = self.passages["article_pos"].to_numpy()
        self.bm25 = BM25Index.build([bm25_tokens(t) for t in texts])
        self.vectors = np.eye(3, dtype=np.float32)
        self.article_vectors = self.vectors
        self.faiss = FakeFaiss(self.vectors)


class FakeEmbedder:
    def encode_queries(self, texts):
        q = texts[0].lower()
        return np.array([[("vàng" in q) * 1.0, ("bóng" in q or "tuyển" in q) * 1.0, ("điện thoại" in q) * 1.0]],
                        dtype=np.float32)


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.corpus = make_corpus()
        self.retriever = Retriever(self.corpus, FakeIndex(self.corpus), get_settings())

    def test_bm25_search_and_filters(self):
        hits = self.retriever.search("đấu thầu vàng", system="bm25", k=3)
        self.assertEqual(hits[0].article_id, "a1")
        self.assertEqual(self.retriever.search("đấu thầu vàng", system="bm25", filters=Filters(sources=("tuoitre",))), [])

    def test_dense_with_filter_uses_subset(self):
        with patch("newsbot.models.get_embedder", return_value=FakeEmbedder()):
            hits = self.retriever.search("đội tuyển bóng đá", system="dense", filters=Filters(categories=("sports", "tech")))
        self.assertEqual(hits[0].article_id, "a2")
        self.assertTrue(all(h.article_id in {"a2", "a3"} for h in hits))


class FakeLLM:
    def __init__(self):
        self.messages = []

    def stream(self, messages, **kwargs):
        self.messages.append(messages)
        yield "Giá vàng tăng 2 triệu đồng mỗi lượng [1]."

    def structured(self, messages, schema, **kwargs):
        self.messages.append(messages)
        if schema.__name__ == "Followups":
            return schema(questions=["Vì sao giá vàng tăng?", "vì sao giá vàng tăng?", "Ai đấu thầu vàng?",
                                     "Giá vàng tăng bao nhiêu?", "Tóm tắt bài 1"])
        return schema(reason="khớp đáp án", verdict="correct")


class AssistantTests(unittest.TestCase):
    def setUp(self):
        from newsbot.assistant import Assistant, State

        corpus = make_corpus()
        self.bot = Assistant(get_settings(), corpus, FakeIndex(corpus))
        self.bot.__dict__["llm"] = FakeLLM()
        self.state = State()

    def test_plan_schema_uses_values_from_the_data(self):
        schema = self.bot.Plan.model_json_schema()
        enum = schema["properties"]["sources"]["items"]["enum"]
        self.assertEqual(sorted(enum), ["tienphong", "tuoitre", "vnexpress"])

    def test_unnamed_filters_are_dropped(self):
        plan = self.bot.Plan(action="latest", query="giá vàng", sources=["tienphong", "tuoitre"],
                             categories=["economy"])
        checked = self.bot.check_plan(plan, "Tin mới nhất về giá vàng của báo Tuổi Trẻ", self.state)
        self.assertEqual(checked.sources, ["tuoitre"])
        self.assertEqual(checked.categories, [])

    def test_filters_from_the_previous_turn_are_kept(self):
        self.state.last_plan = {"action": "latest", "sources": ["tuoitre"]}
        plan = self.bot.Plan(action="latest", query="giá vàng", sources=["tuoitre"], more=True)
        self.assertEqual(self.bot.check_plan(plan, "bài khác", self.state).sources, ["tuoitre"])

    def test_short_classify_without_an_article_becomes_a_question(self):
        plan = self.bot.Plan(action="classify", query="Tiền đạo người Indonesia cao bao nhiêu?")
        self.assertEqual(self.bot.check_plan(plan, "Tiền đạo người Indonesia cao bao nhiêu?", self.state).action,
                         "answer")

    def test_lists_are_narrated_and_chat_streams(self):
        reply = self.bot.run_action("latest", self.state)
        self.assertEqual(reply.kind, "list")
        self.assertTrue("".join(reply.chunks()))
        self.assertIn("DANH SÁCH", self.bot.llm.messages[-1][-1]["content"])
        reply = self.bot.execute(self.bot.Plan(action="chat"), "Cảm ơn bạn nhé", self.state)
        self.assertTrue("".join(reply.chunks()))
        self.assertEqual(self.bot.llm.messages[-1][-1], {"role": "user", "content": "Cảm ơn bạn nhé"})

    def test_explain_uses_the_explain_prompt(self):
        with patch("newsbot.models.get_embedder", return_value=FakeEmbedder()),              patch.object(self.bot.retriever, "rerank", side_effect=lambda q, c: [(p, 1.0) for p in c]):
            reply = self.bot.execute(self.bot.Plan(action="explain", query="Vì sao giá vàng biến động?"), "", self.state)
            "".join(reply.chunks())
        self.assertIn("Giải thích", self.bot.llm.messages[-1][0]["content"])
        self.assertEqual(reply.sources[0]["article_id"], "a1")

    def test_followups_are_deduplicated_and_capped(self):
        reply = self.bot.run_action("latest", self.state)
        "".join(reply.chunks())
        questions = self.bot.followups("Vì sao giá vàng tăng?", reply, self.state)
        self.assertEqual(questions, ["Ai đấu thầu vàng?", "Giá vàng tăng bao nhiêu?", "Tóm tắt bài 1"])

    def test_classifying_a_corpus_article_reports_its_label(self):
        self.bot.run_action("latest", self.state)
        with patch("newsbot.classify.predict_vector",
                   return_value={"category": "sports", "category_label": "Thể thao", "confidence": 1.0}):
            reply = self.bot.execute(self.bot.Plan(action="classify", article_refs=[1]), "Phân loại bài 1", self.state)
        self.assertIn("(theo báo)", reply.text)
        self.assertNotIn("%", reply.text)

    def test_latest_then_numbered_reference(self):
        reply = self.bot.run_action("latest", self.state)
        self.assertEqual(reply.kind, "list")
        self.assertEqual(self.state.items, ["a2", "a3", "a1"])
        reply = self.bot.run_action("answer", self.state, refs=[3], query="Giá vàng tăng bao nhiêu?")
        text = "".join(reply.chunks())
        self.assertIn("[1]", text)
        self.assertEqual(reply.sources[0]["article_id"], "a1")
        self.assertEqual(self.state.open_article, "a1")

    def test_more_excludes_articles_already_shown(self):
        self.bot.run_action("latest", self.state, count=1)
        self.assertEqual(self.state.items, ["a2"])
        plan = self.bot.Plan(action="latest", count=1, more=True)
        self.bot.execute(plan, "bài khác", self.state)
        self.assertEqual(self.state.items, ["a3"])

    def test_answer_without_target_retrieves_and_cites(self):
        with patch("newsbot.models.get_embedder", return_value=FakeEmbedder()), \
             patch.object(self.bot.retriever, "rerank", side_effect=lambda q, c: [(p, 1.0) for p in c]):
            reply = self.bot.run_action("answer", self.state, query="Ngân hàng Nhà nước đấu thầu vàng không?")
            "".join(reply.chunks())
        self.assertEqual(reply.sources[0]["article_id"], "a1")
        self.assertIn("NGUỒN", self.bot.llm.messages[-1][-1]["content"])


class EvaluationReportTests(unittest.TestCase):
    def test_bootstrap_interval_contains_the_mean(self):
        from newsbot.eval.run import bootstrap_ci

        low, high = bootstrap_ci([1.0] * 15 + [0.0] * 5)
        self.assertLessEqual(low, 0.75)
        self.assertGreaterEqual(high, 0.75)
        self.assertLess(high - low, 0.6)

    def test_answerable_and_unanswerable_items_are_scored_apart(self):
        from newsbot.assistant import Reply
        from newsbot.eval.qa_set import EvalItem
        from newsbot.eval.run import evaluate_qa, summary_markdown

        class Bot:
            llm = FakeLLM()

            def respond(self, question, state):
                return Reply("answer", "Giá vàng tăng 2 triệu đồng [1].", plan={"action": "answer"},
                             sources=[{"article_id": "a1"}])

        items = [EvalItem(id=f"q{i}", question="Giá vàng tăng bao nhiêu?", answer="2 triệu đồng", evidence="",
                          article_id="a1", chunk_id=0, passage="", lexical_overlap=i / 10) for i in range(5)]
        items.append(EvalItem(id="u1", question="Ai sẽ mua vàng?", answer="", evidence="", article_id="a1",
                              chunk_id=0, passage="", answerable=False))
        with patch("newsbot.runtime.unload_ollama_models"):
            result = evaluate_qa(Bot(), items, get_settings())
        self.assertEqual(result["metrics"]["contains"]["n"], 5)
        self.assertEqual(result["metrics"]["judge_correct"]["mean"], 1.0)
        self.assertEqual(result["unanswerable"]["admits_not_found"]["n"], 1)
        self.assertIn("low_overlap", result["by_overlap"])
        report = {"items": 6, "answerable_items": 5, "verified_items": 0, "mean_lexical_overlap": 0.2,
                  "settings": {"llm": "x", "judge": "y", "embedding": "e", "reranker": "r"}, "qa": result}
        self.assertIn("Unreviewed draft", summary_markdown(report))


if __name__ == "__main__":
    unittest.main()
