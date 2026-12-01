"""Unit tests for hybrid retrieval, phrase priority, source filtering, and follow-up context."""

from __future__ import annotations

from datetime import datetime
import unittest
from unittest.mock import patch

from sqlalchemy import Column, DateTime, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from database import repository as repo
from nlp import intent_handler as handler
from rag import pipeline as rag


class TestHybridSearchAndEdgeCases(unittest.TestCase):
    def test_single_entity_keyword_extraction_and_title_overlap(self):
        self.assertEqual(rag.get_keyword_list("Tìm một bài nhắc đến Mbappe"), ["mbappe"])
        self.assertEqual(rag.get_keyword_list("Find one mentioning Mbappe"), ["mbappe"])

        item = {
            "title": "Tổng biên tập France Football: 'Mbappe đã có lúc dẫn đầu cuộc đua'",
            "sapo": "",
            "text": "Mbappé từng dẫn đầu cuộc đua Quả Bóng Vàng.",
        }
        self.assertTrue(rag.has_title_overlap("Find one mentioning Mbappe", item))
        self.assertTrue(rag.has_lexical_overlap("Tìm bài nhắc đến Mbappé", item))

    def test_out_of_dataset_entity_returns_empty_without_faiss_hallucination(self):
        fake_metadata = [
            {
                "article_id": "art-1",
                "chunk_id": 0,
                "title": "Hệ thống thanh toán quốc tế Swift cập nhật mới",
                "sapo": "Ngân hàng áp dụng chuẩn mới",
                "source": "vnexpress",
                "category": "economy",
                "url": "https://vnexpress.net/swift-1.html",
                "text": "Giao dịch qua Swift đạt kỷ lục trong quý này.",
            }
        ]
        with patch.object(rag, "search_fts_articles", return_value=[]), patch.object(
            rag, "search_vectors", return_value=([0.75], [0], fake_metadata)
        ):
            results = rag.retrieve("Tìm bài nhắc đến Taylor Swift", candidate_k=10, top_k=5)

        self.assertEqual(results, [])

    def test_hybrid_retrieve_recovers_single_entity_missed_by_faiss(self):
        fts_hits = [
            {
                "article_id": "vne_sports_0001",
                "title": "Tổng biên tập France Football: 'Mbappe đã có lúc dẫn đầu cuộc đua'",
                "sapo": "Phát biểu về cuộc đua Quả Bóng Vàng.",
                "body": "Đoạn 1 chung chung.\n\nMbappe có cơ hội lớn ở mùa giải này.",
                "source": "vnexpress",
                "category": "sports",
                "url": "https://vnexpress.net/mbappe.html",
                "published_at": "2026-10-27 11:26:00",
                "published_at_display": "27/10/2026 11:26",
                "similarity": 0.91,
            }
        ]
        with patch.object(rag, "search_fts_articles", return_value=fts_hits), patch.object(
            rag, "search_vectors", return_value=([], [], [])
        ):
            results = rag.retrieve("Find one mentioning Mbappe", candidate_k=10, top_k=5)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["article_id"], "vne_sports_0001")
        self.assertIn("Mbappe", results[0]["text"])

    def test_contiguous_phrase_beats_scattered_syllables_in_latest_topic_search(self):
        Base = declarative_base()

        class TestArticle(Base):
            __tablename__ = "test_phrase_articles"
            id = Column(String, primary_key=True)
            title = Column(Text)
            sapo = Column(Text)
            body = Column(Text)
            source = Column(String)
            url = Column(Text)
            category = Column(String)
            published_at = Column(DateTime)

        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        TestSession = sessionmaker(bind=engine)
        db = TestSession()
        db.add_all(
            [
                TestArticle(
                    id="mbappe_false_hit",
                    title="Đánh giá Quả Bóng Vàng của Mbappe",
                    sapo="",
                    body="Chuyên gia đánh giá cơ hội giành Quả Bóng Vàng.",
                    source="vnexpress",
                    url="https://example.com/mbappe",
                    category="sports",
                    published_at=datetime(2026, 11, 5, 11, 26),
                ),
                TestArticle(
                    id="gold_true_hit",
                    title="Giá vàng hôm nay tăng mạnh",
                    sapo="Giá vàng SJC tăng 2 triệu đồng.",
                    body="Thị trường vàng trong nước biến động.",
                    source="tienphong",
                    url="https://example.com/gold",
                    category="economy",
                    published_at=datetime(2026, 11, 1, 9, 0),
                ),
            ]
        )
        db.commit()
        db.close()

        articles, total_count, dated_count = repo.search_latest_topic_articles(
            ["giá", "vàng"],
            limit=10,
            session_factory=TestSession,
            article_model=TestArticle,
        )
        engine.dispose()

        self.assertEqual(total_count, 1)
        self.assertEqual(dated_count, 1)
        self.assertEqual([item["article_id"] for item in articles], ["gold_true_hit"])

    def test_source_extraction_and_mention_routing(self):
        self.assertEqual(
            handler._extract_source("Tìm bài trên báo VnExpress về giá vàng"),
            "vnexpress",
        )
        self.assertEqual(
            handler._extract_source("Tin thể thao của Tuổi Trẻ"),
            "tuoitre",
        )

        mock_sources = [
            {
                "article_id": "vne_sports_0001",
                "title": "Mbappe dẫn đầu cuộc đua",
                "source": "vnexpress",
                "url": "https://vnexpress.net/mbappe.html",
                "similarity": 0.95,
            }
        ]
        with patch.object(handler, "predict_intent", return_value="question_answering"), patch.object(
            handler, "_search_sources", return_value=mock_sources
        ) as mock_search, patch.object(handler, "ask") as mock_ask:
            answer, sources = handler.handle_intent("Find one mentioning Mbappe")

        mock_search.assert_called_once_with("Find one mentioning Mbappe")
        mock_ask.assert_not_called()
        self.assertIn("Mbappe dẫn đầu cuộc đua", answer)
        self.assertEqual(sources, mock_sources)

    def test_followup_ordinal_summarization_uses_previous_sources(self):
        context_sources = [
            {
                "article_id": "art-1",
                "title": "Bài thứ nhất",
                "source": "vnexpress",
                "url": "https://vnexpress.net/1.html",
            },
            {
                "article_id": "art-2",
                "title": "Bài thứ hai",
                "source": "tuoitre",
                "url": "https://tuoitre.vn/2.html",
            },
        ]
        fake_content = {
            "article_id": "art-2",
            "title": "Bài thứ hai",
            "sapo": "Tóm tắt sapo",
            "body": "Bản tóm tắt ngắn gọn. Nội dung đầy đủ của bài báo thứ hai.",
            "source": "tuoitre",
            "category": "economy",
            "published_at_display": "27/10/2026 09:00",
        }
        with patch.object(handler, "get_article_content", return_value=fake_content) as mock_get, patch.object(
            handler, "_load_summarizer", return_value=lambda body: "Bản tóm tắt ngắn gọn."
        ), patch.object(handler, "_search_sources") as mock_search:
            answer, sources = handler.handle_intent(
                "Tóm tắt bài số 2",
                context_sources=context_sources,
            )

        mock_get.assert_called_once_with(article_id="art-2", url="https://tuoitre.vn/2.html")
        mock_search.assert_not_called()
        self.assertIn("Bản tóm tắt ngắn gọn.", answer)
        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["article_id"], "art-2")

    def test_bare_followup_summarization_uses_active_or_first_source(self):
        context_sources = [
            {
                "article_id": "art-1",
                "title": "Bài thứ nhất",
                "source": "vnexpress",
                "url": "https://vnexpress.net/1.html",
            }
        ]
        active_article = {
            "article_id": "art-active",
            "title": "Bài đang xem",
            "source": "tuoitre",
            "url": "https://tuoitre.vn/active.html",
        }
        fake_content = {
            "article_id": "art-active",
            "title": "Bài đang xem",
            "sapo": "Sapo bài đang xem",
            "body": "Tóm tắt bài đang xem. Nội dung đầy đủ bài đang xem.",
            "source": "tuoitre",
        }
        with patch.object(handler, "predict_intent", return_value="summarization"), patch.object(
            handler, "get_article_content", return_value=fake_content
        ) as mock_get, patch.object(
            handler, "_load_summarizer", return_value=lambda body, article_id=None: "Tóm tắt bài đang xem."
        ), patch.object(handler, "_search_sources") as mock_search:
            answer, sources = handler.handle_intent(
                "Tóm tắt giúp tôi",
                context_sources=context_sources,
                active_article=active_article,
            )

        mock_get.assert_called_once_with(article_id="art-active", url="https://tuoitre.vn/active.html")
        mock_search.assert_not_called()
        self.assertIn("Tóm tắt bài đang xem.", answer)
        self.assertEqual(sources[0]["article_id"], "art-active")

    def test_out_of_range_ordinal_returns_bounds_message(self):
        context_sources = [
            {"article_id": "art-1", "title": "Bài 1", "url": "https://example.com/1"},
            {"article_id": "art-2", "title": "Bài 2", "url": "https://example.com/2"},
        ]
        with patch.object(handler, "predict_intent", return_value="summarization"), patch.object(
            handler, "_search_sources"
        ) as mock_search:
            answer, sources = handler.handle_intent(
                "Tóm tắt bài số 9",
                context_sources=context_sources,
            )

        mock_search.assert_not_called()
        self.assertEqual(sources, [])
        self.assertIn("chỉ có 2 bài báo", answer)

    def test_vietnamese_word_ordinal_and_consecutive_drills(self):
        context_sources = [
            {"article_id": "art-1", "title": "Bài 1", "url": "https://example.com/1"},
            {"article_id": "art-2", "title": "Bài 2", "url": "https://example.com/2"},
        ]
        fake_2 = {
            "article_id": "art-2",
            "title": "Bài 2",
            "body": "Tóm tắt bài hai. Toàn văn bài hai.",
            "source": "vnexpress",
        }
        with patch.object(handler, "predict_intent", return_value="summarization"), patch.object(
            handler, "get_article_content", return_value=fake_2
        ) as mock_get, patch.object(
            handler, "_load_summarizer", return_value=lambda body, article_id=None: "Tóm tắt bài hai."
        ):
            answer, sources = handler.handle_intent(
                "Tóm tắt bài thứ hai",
                context_sources=context_sources,
            )

        mock_get.assert_called_once_with(article_id="art-2", url="https://example.com/2")
        self.assertIn("Tóm tắt bài hai.", answer)
        self.assertEqual(sources[0]["article_id"], "art-2")

    def test_implicit_followup_qa_on_active_article(self):
        active_article = {
            "article_id": "art-active",
            "title": "Giá vàng lập đỉnh mới",
            "sapo": "Thị trường vàng biến động mạnh.",
            "source": "vnexpress",
            "url": "https://vnexpress.net/gold.html",
        }
        fake_content = {
            "article_id": "art-active",
            "title": "Giá vàng lập đỉnh mới",
            "sapo": "Thị trường vàng biến động mạnh.",
            "body": "Nguyên nhân tăng giá là do nhu cầu trú ẩn tăng cao.",
            "source": "vnexpress",
        }
        with patch.object(handler, "predict_intent", return_value="question_answering"), patch.object(
            handler, "get_article_content", return_value=fake_content
        ), patch.object(
            handler, "generate_answer", return_value="Do nhu cầu trú ẩn tăng cao [Nguồn 1]."
        ) as mock_gen, patch.object(handler, "ask") as mock_ask:
            answer, sources = handler.handle_intent(
                "Nguyên nhân là gì?",
                active_article=active_article,
            )

        mock_ask.assert_not_called()
        mock_gen.assert_called_once()
        self.assertIn("nhu cầu trú ẩn", answer)
        self.assertEqual(sources[0]["article_id"], "art-active")

    def test_concise_reading_text_and_fast_first_tts_chunk(self):
        from voice.reading_text import build_reading_text
        from voice.tts_adapter import _split_long_text

        long_list = "\n".join(
            [f"## 10 bài báo mới nhất theo ngày đăng đã lưu"]
            + [
                f"{i}. **Tiêu đề bài báo số {i}** — vnexpress\n   Ngày đăng theo dữ liệu lưu: 27/10/2026 0{i % 10}:00\n   https://example.com/{i}"
                for i in range(1, 11)
            ]
        )
        spoken = build_reading_text(long_list, max_list_items=3)
        self.assertIn("Tiêu đề bài báo số 1", spoken)
        self.assertIn("Tiêu đề bài báo số 3", spoken)
        self.assertNotIn("Tiêu đề bài báo số 4", spoken)
        self.assertIn("hiển thị trên màn hình", spoken)

        sample = (
            "Đây là câu đầu tiên ngắn gọn để bắt đầu phát âm thanh nhanh nhất có thể. "
            "Câu thứ hai tiếp tục cung cấp chi tiết đầy đủ hơn về sự kiện chính hôm nay. "
            "Câu thứ ba bổ sung thêm số liệu và bối cảnh liên quan từ bài báo gốc."
        )
        chunks = _split_long_text(sample, max_chars=380, first_chunk_max_chars=160)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertLessEqual(len(chunks[0]), 160)
        self.assertEqual(
            chunks[0],
            "Đây là câu đầu tiên ngắn gọn để bắt đầu phát âm thanh nhanh nhất có thể.",
        )

    def test_summarizer_caches_by_article_id_and_caps_chunks(self):
        from processing import summarizer as summ

        summ._SUMMARY_CACHE.clear()
        long_body = " ".join(["Từ khóa nội dung báo chí."] * 350)
        with patch.object(
            summ,
            "summarize_chunks_batch",
            return_value=["Tóm tắt đoạn 1.", "Tóm tắt đoạn 2."],
        ) as mock_batch:
            first = summ.summarize(long_body, article_id="art-cache-1")
            second = summ.summarize(long_body, article_id="art-cache-1")

        self.assertEqual(first, "Tóm tắt đoạn 1. Tóm tắt đoạn 2.")
        self.assertEqual(second, first)
        mock_batch.assert_called_once()
        passed_chunks = mock_batch.call_args[0][0]
        self.assertLessEqual(len(passed_chunks), summ.MAX_SUMMARY_CHUNKS)

    def test_stream_answer_falls_back_gracefully_when_ollama_fails(self):
        fake_articles = [
            {
                "article_id": "vne-1",
                "title": "Thị trường chứng khoán hồi phục",
                "source": "vnexpress",
                "sapo": "VN-Index tăng 15 điểm trong phiên sáng.",
                "texts": ["Thanh khoản cải thiện rõ rệt."],
            }
        ]
        with patch.object(rag, "_resolve_ollama_model", return_value="sailor2:1b"), patch.object(
            rag.ollama, "chat", side_effect=ConnectionError("Ollama offline")
        ):
            output = "".join(rag.stream_answer("VN-Index tăng bao nhiêu?", fake_articles))

        # Clean Vietnamese fallback without technical/model jargon, quoting the passage.
        self.assertIn("Hiện chưa thể tổng hợp câu trả lời tự động", output)
        self.assertNotIn("Ollama", output)
        self.assertNotIn("Qwen", output)
        self.assertIn("> VN-Index tăng 15 điểm trong phiên sáng. [Nguồn 1]", output)


class TestDenseFilterAndFinanceEvidence(unittest.TestCase):
    SWIFT_PAYMENTS = {
        "article_id": "art-1",
        "chunk_id": 0,
        "title": "Hệ thống thanh toán quốc tế Swift cập nhật mới",
        "sapo": "Ngân hàng áp dụng chuẩn mới",
        "source": "vnexpress",
        "category": "economy",
        "url": "https://vnexpress.net/swift-1.html",
        "text": "Giao dịch qua Swift đạt kỷ lục trong quý này.",
    }

    def test_entity_terms_detects_names_in_any_case(self):
        self.assertEqual(rag.entity_terms("Tìm bài nhắc đến Mbappé"), {"mbappe"})
        self.assertEqual(rag.entity_terms("tìm bài về taylor swift"), {"taylor", "swift"})
        self.assertEqual(rag.entity_terms("Mưa lớn tại Nghệ An"), {"nghe", "an"})
        self.assertEqual(rag.entity_terms("giá xăng tăng mạnh"), set())
        self.assertEqual(rag.entity_terms("Tin kinh tế trên VnExpress"), set())

    def test_lowercase_unknown_entity_still_returns_nothing(self):
        with patch.object(rag, "search_fts_articles", return_value=[]), patch.object(
            rag, "search_vectors", return_value=([0.9], [0], [self.SWIFT_PAYMENTS])
        ):
            results = rag.retrieve("tìm bài về taylor swift", candidate_k=10, top_k=5)

        self.assertEqual(results, [])

    def test_paraphrased_dense_hit_is_kept_but_ranked_below_lexical_match(self):
        paraphrase = {
            "article_id": "para-1",
            "chunk_id": 0,
            "title": "Hộ kinh doanh chật vật khi nhiên liệu đắt đỏ",
            "sapo": "",
            "source": "tuoitre",
            "category": "economy",
            "url": "https://tuoitre.vn/para-1.html",
            "text": "Nhiều hộ kinh doanh phải cắt giảm chi tiêu vì nhiên liệu đắt đỏ.",
        }
        lexical = {
            "article_id": "lex-1",
            "chunk_id": 0,
            "title": "Giá xăng tăng lần thứ ba liên tiếp",
            "sapo": "",
            "source": "vnexpress",
            "category": "economy",
            "url": "https://vnexpress.net/lex-1.html",
            "text": "Người dân lo lắng khi giá xăng tăng.",
        }
        with patch.object(rag, "search_fts_articles", return_value=[]), patch.object(
            rag, "search_vectors", return_value=([0.79, 0.78], [0, 1], [paraphrase, lexical])
        ):
            results = rag.retrieve("người dân lo lắng vì giá xăng tăng", candidate_k=10, top_k=5)

        self.assertEqual([r["article_id"] for r in results], ["lex-1", "para-1"])

    def test_sources_are_ordered_newest_first(self):
        ordered = rag.order_by_date([
            {"title": "cũ", "published_at": "2026-09-23 12:00:00"},
            {"title": "mới", "published_at": "2026-10-27 11:07:00"},
        ])
        self.assertEqual([a["title"] for a in ordered], ["mới", "cũ"])

    def test_location_match_applies_soft_boost_without_rejecting_other_hits(self):
        dn_hit = {
            "article_id": "dn-1",
            "chunk_id": 0,
            "title": "Hội thảo công nghệ tại Đà Nẵng",
            "sapo": "",
            "source": "vnexpress",
            "category": "tech",
            "url": "https://vnexpress.net/dn-1.html",
            "text": "Hội thảo công nghệ diễn ra tại Đà Nẵng với nhiều diễn giả.",
        }
        hn_hit = {
            "article_id": "hn-1",
            "chunk_id": 0,
            "title": "Hội thảo công nghệ tại Hà Nội",
            "sapo": "",
            "source": "tuoitre",
            "category": "tech",
            "url": "https://tuoitre.vn/hn-1.html",
            "text": "Hội thảo công nghệ diễn ra tại Hà Nội thu hút đông đảo khách mời.",
        }
        with patch.object(rag, "search_fts_articles", return_value=[]), patch.object(
            rag, "search_vectors", return_value=([0.85, 0.80], [0, 1], [hn_hit, dn_hit])
        ):
            results = rag.retrieve("hội thảo công nghệ tại đà nẵng", candidate_k=10, top_k=5)

        self.assertEqual([r["article_id"] for r in results], ["dn-1", "hn-1"])

class TestQuestionRoutingAndAccentMatching(unittest.TestCase):
    def _routed_intent(self, question: str, classifier_intent: str) -> str:
        seen: list[str] = []
        with patch.object(handler, "predict_intent", return_value=classifier_intent), patch.object(
            handler, "retrieve", return_value=[]
        ), patch("builtins.print", side_effect=lambda *a, **k: seen.append(" ".join(map(str, a)))):
            handler._execute_turn_plan(question)
        line = next(item for item in seen if item.startswith("[INTENT]"))
        return line.split()[1]

    def test_question_words_route_to_question_answering(self):
        cases = {
            "Người dân lo lắng thế nào khi giá xăng tăng?": "latest_topic_search",
            "Vì sao giá vàng tăng mạnh": "semantic_search",
            "Ai là người giành Quả Bóng Vàng 2026?": "semantic_search",
        }
        for question, classifier_intent in cases.items():
            with self.subTest(question=question):
                self.assertEqual(self._routed_intent(question, classifier_intent), "question_answering")

    def test_search_and_browse_requests_are_not_turned_into_questions(self):
        cases = {
            "Tìm bài nhắc đến Mbappe?": ("semantic_search", "semantic_search"),
            "Có nội dung nào về thị trường lao động?": ("semantic_search", "semantic_search"),
            "Chuyên mục thể thao có gì?": ("topic_search", "topic_search"),
            "Bạn là ai?": ("introduction", "introduction"),
        }
        for question, (classifier_intent, expected) in cases.items():
            with self.subTest(question=question):
                self.assertEqual(self._routed_intent(question, classifier_intent), expected)

    def test_new_question_is_not_answered_from_unrelated_active_article(self):
        fuel_article = {
            "article_id": "fuel-1",
            "title": "Châu Âu chạy đua ứng phó khủng hoảng giá xăng dầu",
            "sapo": "Giá xăng dầu tăng vọt, châu Âu mạnh tay giảm thuế.",
            "source": "vnexpress",
            "url": "https://vnexpress.net/fuel-1.html",
        }
        fuel_content = {**fuel_article, "body": "Giá nhiên liệu tăng mạnh khiến người dân lo lắng."}
        with patch.object(handler, "predict_intent", return_value="semantic_search"), patch.object(
            handler, "get_article_content", return_value=fuel_content
        ), patch.object(handler, "_handle_target_article") as mock_target, patch.object(
            handler, "retrieve", return_value=[]
        ):
            handler._execute_turn_plan("Vì sao giá vàng tăng mạnh?", active_article=fuel_article)
            mock_target.assert_not_called()

            handler._execute_turn_plan("Giá xăng dầu tăng bao nhiêu?", active_article=fuel_article)
            mock_target.assert_called_once()

    def test_accented_keywords_need_matching_accents(self):
        self.assertEqual(rag.matched_keywords(["giá", "xăng"], "Món quà cho mẹ ở Gia Lai"), set())
        self.assertEqual(rag.matched_keywords(["tăng"], "Quà tặng cho phụ nữ"), set())
        self.assertEqual(rag.matched_keywords(["giá"], "Giá xăng hôm nay"), {"giá"})
        # Unaccented input and foreign names still match loosely.
        self.assertEqual(rag.matched_keywords(["gia", "xang"], "Giá xăng tăng"), {"gia", "xang"})
        self.assertEqual(rag.matched_keywords(["mbappé"], "Mbappe ghi bàn"), {"mbappé"})

    def test_title_bonus_ignores_accent_collisions(self):
        question = "Người dân lo lắng thế nào khi giá xăng tăng?"
        gia_lai = {"title": "Món quà tháng 10 cho những người mẹ khó khăn miền núi Gia Lai"}
        fuel = {"title": "Xăng tăng gần 5.000 đồng/lít, người dân lo giá hàng hóa"}
        self.assertFalse(rag.has_title_overlap(question, gia_lai))
        self.assertTrue(rag.has_title_overlap(question, fuel))

    def test_fts_hit_matching_only_without_accents_is_demoted(self):
        loose_hit = {
            "article_id": "gift-1",
            "title": "Món quà tháng 10 cho những người mẹ ở Gia Lai",
            "sapo": "",
            "body": "Người dân Gia Lai lo lắng về xăng. Quà tặng cho mẹ.",
            "source": "tuoitre",
            "category": "news",
            "url": "https://tuoitre.vn/gift-1.html",
            "similarity": 0.83,
            "fts_tier": 1,
        }
        with patch.object(rag, "search_fts_articles", return_value=[loose_hit]), patch.object(
            rag, "search_vectors", return_value=([], [], [])
        ):
            results = rag.retrieve("người dân lo lắng vì giá xăng tăng", candidate_k=10, top_k=5)

        self.assertEqual(len(results), 1)
        self.assertLessEqual(results[0]["similarity"], rag.FTS_LOOSE_MATCH_SCORE)


class TestNewArchitectureUnits(unittest.TestCase):
    def test_sqlite_chunk_metadata_and_get_chunks_by_vector_ids(self):
        from database.db import Article, ArticleChunk, Base
        from nlp.vector_store import SQLiteChunkMetadata

        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        TestSession = sessionmaker(bind=engine)
        db = TestSession()
        db.add_all(
            [
                Article(
                    id="a1",
                    source="vnexpress",
                    category="economy",
                    title="Giá vàng sáng nay",
                    url="https://vnexpress.net/a1.html",
                    sapo="Giá vàng tăng nhẹ.",
                    body="Nội dung bài 1.",
                    published_at=datetime(2026, 10, 27, 8, 30),
                ),
                Article(
                    id="a2",
                    source="tuoitre",
                    category="sports",
                    title="Đội tuyển thắng trận",
                    url="https://tuoitre.vn/a2.html",
                    sapo="Chiến thắng 2-0.",
                    body="Nội dung bài 2.",
                    published_at=datetime(2026, 10, 26, 19, 0),
                ),
            ]
        )
        db.add_all(
            [
                ArticleChunk(vector_id=0, article_id="a1", chunk_id=0, text="Đoạn 0 bài 1"),
                ArticleChunk(vector_id=1, article_id="a1", chunk_id=1, text="Đoạn 1 bài 1"),
                ArticleChunk(vector_id=2, article_id="a2", chunk_id=0, text="Đoạn 0 bài 2"),
            ]
        )
        db.commit()
        db.close()

        try:
            with patch.object(repo, "SessionLocal", TestSession), patch.object(
                repo, "ensure_db_initialized"
            ):
                batch = repo.get_chunks_by_vector_ids([2, 0, -1, 99, 2])
                self.assertEqual(set(batch.keys()), {0, 2})
                self.assertEqual(batch[0]["article_id"], "a1")
                self.assertEqual(batch[0]["title"], "Giá vàng sáng nay")
                self.assertEqual(batch[0]["text"], "Đoạn 0 bài 1")
                self.assertEqual(batch[0]["published_at_display"], "27/10/2026 08:30")
                self.assertEqual(batch[2]["source"], "tuoitre")

                meta = SQLiteChunkMetadata(3)
                self.assertEqual(len(meta), 3)
                self.assertEqual(meta[1]["text"], "Đoạn 1 bài 1")
                self.assertEqual(set(meta.get_many([0, 2]).keys()), {0, 2})
                with self.assertRaises(IndexError):
                    _ = meta[3]
                with self.assertRaises(IndexError):
                    _ = meta[-1]
        finally:
            engine.dispose()

    def test_clean_body_text_fixes_datelines_preserves_brands_and_dedups_sapo(self):
        sapo = "Sáng 22/10, thời tiết tại Sơn La chuyển lạnh và có sương mù nhẹ."
        glued_sapo = "Sơn LaSáng 22/10, thời tiết tại Sơn La chuyển lạnh và có sương mù nhẹ."
        body = (
            f"{glued_sapo}\n\n"
            "MỹRapper Diddy tiếp tục bị kiện tại tòa liên bang.\n\n"
            "VnExpress đưa tin iPhone và TikTok cùng YouTube ra mắt tính năng mới.\n\n"
            "VnExpress đưa tin iPhone và TikTok cùng YouTube ra mắt tính năng mới."
        )
        cleaned = repo._clean_body_text(body, sapo)
        self.assertNotIn("chuyển lạnh và có sương mù nhẹ.", cleaned)
        self.assertIn("Mỹ Rapper Diddy", cleaned)
        self.assertIn("VnExpress đưa tin iPhone và TikTok cùng YouTube", cleaned)
        self.assertEqual(cleaned.count("VnExpress đưa tin iPhone"), 1)

        # When body is only the sapo itself, it must not be wiped to empty.
        only_sapo = repo._clean_body_text(sapo, sapo)
        self.assertEqual(only_sapo, sapo)

    def test_build_rag_messages_includes_bounded_chat_history(self):
        articles = [
            {
                "title": "Dự án trường học ở Sơn La",
                "source": "vnexpress",
                "published_at_display": "22/10/2026 09:00",
                "texts": ["Tổng kinh phí gần 3 tỷ đồng."],
            }
        ]
        long_msg = "Từ " * 200
        history = [
            {"role": "user", "content": "Lượt 1"},
            {"role": "assistant", "content": "Trả lời 1"},
            {"role": "user", "content": "Lượt 2"},
            {"role": "assistant", "content": long_msg},
            {"role": "user", "content": "Dự án này ở đâu?"},
            {"role": "assistant", "content": "Tại Sơn La."},
            # Duplicate of current question at the tail should be trimmed.
            {"role": "user", "content": "Tổng kinh phí là bao nhiêu?"},
        ]
        messages = rag._build_rag_messages(
            "Tổng kinh phí là bao nhiêu?",
            articles,
            chat_history=history,
            list_positions=[3],
        )
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[-1]["role"], "user")
        self.assertIn("Bài 3 trong danh sách", messages[-1]["content"])
        self.assertIn("NGỮ CẢNH:", messages[-1]["content"])
        # System + up to 4 history turns + current user turn.
        history_slice = messages[1:-1]
        self.assertEqual(len(history_slice), 4)
        self.assertEqual(
            [(m["role"], m["content"]) for m in history_slice if m["role"] == "user"],
            [("user", "Lượt 2"), ("user", "Dự án này ở đâu?")],
        )
        self.assertTrue(all(len(m["content"]) <= 400 for m in history_slice))

    def test_recommender_user_profile_article_and_cold_start(self):
        from nlp.recommender import (
            UserProfile,
            recommend_for_article,
            recommend_for_profile,
            record_interaction,
        )

        profile = UserProfile()
        for idx in range(35):
            record_interaction(
                profile,
                article={
                    "article_id": f"art-{idx}",
                    "title": f"Bài báo kinh tế số {idx}",
                    "category": "economy" if idx % 2 == 0 else "tech",
                },
                query=f"chủ đề {idx}",
            )
        self.assertEqual(len(profile.viewed_article_ids), 30)
        self.assertEqual(len(profile.viewed_titles), 30)
        self.assertEqual(len(profile.topic_queries), 15)
        self.assertEqual(profile.category_counts["economy"], 18)
        self.assertEqual(profile.category_counts["tech"], 17)

        sample_articles = [
            {"article_id": "base-1", "title": "Giá vàng tăng mạnh", "category": "economy", "source": "vnexpress"},
            {"article_id": "sim-1", "title": "Thị trường vàng lập đỉnh", "category": "economy", "source": "tuoitre"},
            {"article_id": "sim-2", "title": "Chứng khoán khởi sắc", "category": "economy", "source": "tienphong"},
            {"article_id": "other-1", "title": "Đội tuyển Việt Nam tập luyện", "category": "sports", "source": "vnexpress"},
        ]

        with patch("nlp.recommender.search_fts_articles", return_value=[sample_articles[0], sample_articles[1]]), patch(
            "nlp.recommender.get_latest_articles", return_value=(sample_articles[2:], 2, 2)
        ):
            recs = recommend_for_article(sample_articles[0], limit=2, exclude_ids={"other-1"})
            self.assertEqual([r["article_id"] for r in recs], ["sim-1", "sim-2"])

        with patch("nlp.recommender.search_fts_articles", return_value=[]), patch(
            "nlp.recommender.get_latest_articles",
            side_effect=lambda limit=2, category=None: (
                ([a for a in sample_articles if category in (None, a["category"])][:limit], 1, 1)
            ),
        ):
            cold_recs, cold_caption = recommend_for_profile(None, limit=3)
            self.assertEqual(cold_caption, "Tin nổi bật hôm nay")
            self.assertGreaterEqual(len(cold_recs), 2)

            warm_profile = record_interaction(
                UserProfile(),
                article={"article_id": "base-1", "title": "Giá vàng tăng mạnh", "category": "economy"},
            )
            warm_recs, warm_caption = recommend_for_profile(warm_profile, limit=2)
            self.assertIn("Kinh tế", warm_caption)
            self.assertTrue(all(r["article_id"] != "base-1" for r in warm_recs))
            for caption in (cold_caption, warm_caption):
                for jargon in ("FTS5", "FAISS", "PhoBERT", "SQLite"):
                    self.assertNotIn(jargon, caption)

    def test_text_classification_inline_and_article_targets(self):
        fake_pred = {
            "category": "economy",
            "category_display": "Kinh tế",
            "confidence": 0.924,
            "probabilities": {"economy": 0.924},
            "model": "tfidf",
        }
        with patch("nlp.text_classifier.predict_category", return_value=fake_pred) as mock_pred, patch.object(
            handler, "predict_intent", return_value="text_classification"
        ), patch.object(handler, "_search_sources") as mock_search:
            answer, sources = handler.handle_intent(
                "Phân loại văn bản: Giá vàng SJC hôm nay tăng vọt lên mức kỷ lục mới"
            )
        mock_pred.assert_called_once()
        mock_search.assert_not_called()
        self.assertEqual(sources, [])
        self.assertIn("Kinh tế", answer)
        self.assertIn("92.4%", answer)

        target = {
            "article_id": "art-eco-1",
            "title": "Ngân hàng điều chỉnh lãi suất",
            "sapo": "Lãi suất huy động thay đổi.",
            "source": "vnexpress",
            "url": "https://vnexpress.net/eco.html",
        }
        content = {**target, "body": "Nhiều ngân hàng thương mại điều chỉnh biểu lãi suất."}
        with patch("nlp.text_classifier.predict_category", return_value=fake_pred), patch.object(
            handler, "get_article_content", return_value=content
        ):
            outcome = handler.respond_on_article(
                "Phân loại bài này",
                target,
                "classify",
                handler.ConversationState(),
            )
        self.assertEqual(outcome["intent"], "text_classification")
        self.assertIn("Kinh tế", outcome["answer"])
        self.assertEqual(outcome["sources"][0]["article_id"], "art-eco-1")

    def test_vector_store_load_lock_and_embedding_unload(self):
        import tempfile
        from pathlib import Path
        from nlp import semantic_search, vector_store

        self.assertTrue(hasattr(vector_store._LOAD_LOCK, "acquire"))

        class _FakeIndex:
            ntotal = 2
            d = 768

        prev_index, prev_meta = vector_store._index, vector_store._metadata
        vector_store._index = None
        vector_store._metadata = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                fake_index_path = Path(tmp) / "news.index"
                fake_index_path.write_bytes(b"idx")
                fake_idx = _FakeIndex()
                with patch.object(vector_store, "FAISS_INDEX_PATH", fake_index_path), patch.object(
                    vector_store, "ensure_db_initialized"
                ), patch.object(vector_store, "get_chunk_count", return_value=2), patch.object(
                    vector_store.faiss, "read_index", return_value=fake_idx
                ) as mock_read:
                    idx1, meta1 = vector_store.load_vector_database()
                    idx2, meta2 = vector_store.load_vector_database()

                self.assertIs(idx1, fake_idx)
                self.assertIs(idx1, idx2)
                self.assertIs(meta1, meta2)
                self.assertIsInstance(meta1, vector_store.SQLiteChunkMetadata)
                mock_read.assert_called_once()
        finally:
            vector_store._index, vector_store._metadata = prev_index, prev_meta

        semantic_search.unload_embedding_model()
        with patch.object(semantic_search, "_load_embedding_model", return_value=("tok", "mod", "cpu")):
            semantic_search.get_embedding_model()
            self.assertEqual(semantic_search.get_embedding_model.cache_info().currsize, 1)
            semantic_search.unload_embedding_model()
            self.assertEqual(semantic_search.get_embedding_model.cache_info().currsize, 0)

    def test_respond_on_article_forwards_max_sentences(self):
        article = {
            "article_id": "sum-1",
            "title": "Thị trường chứng khoán hôm nay",
            "source": "vnexpress",
            "url": "https://vnexpress.net/sum-1.html",
        }
        content = {**article, "body": "Câu thứ nhất rất dài. Câu thứ hai cũng quan trọng."}
        with patch.object(handler, "get_article_content", return_value=content), patch.object(
            handler, "_load_summarizer", return_value=lambda body, article_id=None: "Câu thứ nhất. Câu thứ hai."
        ):
            outcome = handler.respond_on_article(
                "Tóm tắt 1 câu",
                article,
                "summarize",
                handler.ConversationState(),
            )
        self.assertIn("Câu thứ nhất.", outcome["answer"])
        self.assertNotIn("Câu thứ hai.", outcome["answer"])

    def test_recommendation_forwards_count_and_filters(self):
        with patch.object(handler, "predict_intent", return_value="recommendation"), patch.object(
            handler,
            "recommend_for_profile",
            return_value=([{"article_id": "r1", "title": "Tin gợi ý", "source": "tuoitre"}], "Gợi ý"),
        ) as mock_rec:
            handler.handle_intent(
                "Gợi ý 6 bài báo mới trừ VnExpress",
                source_filter=None,
                category_filter="economy",
            )
        mock_rec.assert_called_once()
        self.assertEqual(mock_rec.call_args.kwargs["limit"], 6)
        self.assertEqual(mock_rec.call_args.kwargs["category"], "economy")
        self.assertEqual(mock_rec.call_args.kwargs["exclude_sources"], ("vnexpress",))

    def test_search_sources_scales_top_k_with_limit_and_list_forwards_fetch(self):
        with patch.object(handler, "retrieve", return_value=[]) as mock_ret:
            handler._search_sources("kinh tế", limit=15)
        self.assertEqual(mock_ret.call_args.kwargs["top_k"], 30)
        self.assertGreaterEqual(mock_ret.call_args.kwargs["candidate_k"], 120)

        with patch.object(handler, "predict_intent", return_value="semantic_search"), patch.object(
            handler, "_search_sources", return_value=[]
        ) as mock_search:
            handler.handle_intent("Tìm 15 bài về giá vàng")
        self.assertEqual(mock_search.call_args.kwargs["limit"], 15)

    def test_search_then_open_forwards_exclude_sources_and_max_sentences(self):
        article = {
            "article_id": "gold-1",
            "title": "Giá vàng biến động",
            "source": "tuoitre",
            "url": "https://tuoitre.vn/gold-1.html",
            "similarity": 0.9,
        }
        content = {**article, "body": "Giá vàng hôm nay tăng mạnh. Chuyên gia khuyến nghị thận trọng."}
        with patch.object(handler, "predict_intent", return_value="summarization"), patch.object(
            handler, "_search_sources", return_value=[article]
        ) as mock_search, patch.object(handler, "get_article_content", return_value=content), patch.object(
            handler, "_load_summarizer", return_value=lambda body, article_id=None: "Giá vàng tăng. Cần thận trọng."
        ):
            outcome = handler._execute_turn_plan(
                "Tóm tắt bài về giá vàng trừ VnExpress trong 1 câu"
            )
        self.assertEqual(mock_search.call_args.kwargs["exclude_sources"], ["vnexpress"])
        self.assertIn("Giá vàng tăng.", outcome["answer"])
        self.assertNotIn("Cần thận trọng.", outcome["answer"])

    def test_followup_answer_forwards_filters_to_fallback_retrieve(self):
        state = handler.ConversationState()
        state.last = handler.TurnRecord(question="Tin kinh tế", intent="semantic_search", topic_words=["vàng"])
        with patch.object(handler, "predict_intent", return_value="question_answering"), patch.object(
            handler, "retrieve", return_value=[]
        ) as mock_ret:
            handler._execute_turn_plan(
                "Nguyên nhân vì sao?",
                state=state,
                source_filter="vnexpress",
                category_filter="economy",
            )
        self.assertEqual(mock_ret.call_args.kwargs["source"], "vnexpress")
        self.assertEqual(mock_ret.call_args.kwargs["category"], "economy")

    def test_resolve_ollama_model_retries_after_transient_error(self):
        prev = rag._RESOLVED_LLM_MODEL
        rag._RESOLVED_LLM_MODEL = None
        try:
            with patch.object(rag.ollama, "list", side_effect=[ConnectionError("offline"), {"models": [{"model": "vigpt:latest"}]}]):
                first = rag._resolve_ollama_model()
                second = rag._resolve_ollama_model()
            self.assertEqual(first, rag.DEFAULT_LLM_MODEL)
            self.assertEqual(second, "vigpt:latest")
        finally:
            rag._RESOLVED_LLM_MODEL = prev

    def test_phobert_centroid_avoids_double_segmentation(self):
        import numpy as np
        from processing.summarizers.extractive import PhoBERTCentroidSummarizer

        with patch("nlp.semantic_search.create_embeddings", return_value=np.ones((3, 4))) as mock_emb:
            summarizer = PhoBERTCentroidSummarizer(num_sentences=2, segmenter=lambda s: s.replace(" ", "_"))
            summarizer.summarize("Câu một ngắn. Câu hai ngắn. Câu ba ngắn.")
        self.assertTrue(mock_emb.call_args.kwargs["presegmented"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
