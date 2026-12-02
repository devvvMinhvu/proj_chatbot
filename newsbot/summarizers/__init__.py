"""Registry of summarization systems compared in the benchmark.

Built-in names:
  lead          Lead-k baseline (first k sentences)
  textrank      TextRank (Mihalcea & Tarau, 2004)
  phobert       PhoBERT sentence centroid + MMR (BERT-based extractive)
  centroid      the configured embedding model (e.g. bge-m3), centroid + MMR
  vit5          ViT5 fine-tuned on VietNews (``summarizer.vit5_model``)
  mt5_xlsum     mT5-base fine-tuned on XL-Sum (T5 family)
  bartpho       BARTpho-syllable fine-tuned for summarization
  llm           the chat LLM (``llm.model``), as used by the chatbot

Any other encoder-decoder model can be used as ``seq2seq:<local path or Hub ID>``,
and another LLM as ``llm:<model name>``.
"""

from __future__ import annotations

from newsbot.config import get_settings
from newsbot.summarizers.abstractive import LLMSummarizer, Seq2SeqSummarizer
from newsbot.summarizers.base import Summarizer
from newsbot.summarizers.extractive import EmbeddingCentroidSummarizer, LeadSummarizer, TextRankSummarizer

MT5_XLSUM_ID = "csebuetnlp/mT5_multilingual_XLSum"
BARTPHO_ID = "vinai/bartpho-syllable"

AVAILABLE_SYSTEMS = ("lead", "textrank", "phobert", "centroid", "vit5", "mt5_xlsum", "bartpho", "llm")


def build_summarizer(name: str, num_sentences: int = 3) -> Summarizer:
    """Create a summarizer by registry name; ``num_sentences`` applies to extractive and LLM ones."""
    key = name.strip()
    if key == "lead":
        return LeadSummarizer(num_sentences=num_sentences)
    if key == "textrank":
        return TextRankSummarizer(num_sentences=num_sentences)
    if key == "phobert":
        return EmbeddingCentroidSummarizer(num_sentences, model_name="vinai/phobert-base", segmenter=True, name="phobert")
    if key == "centroid":
        return EmbeddingCentroidSummarizer(num_sentences, name="centroid")
    if key == "vit5":
        return Seq2SeqSummarizer(get_settings().summarizer.vit5_model, name="vit5", max_input_tokens=1024,
                                 local_files_only=False)
    if key == "mt5_xlsum":
        # Settings from the model card: 512 input tokens, beam 4, max 84, no_repeat_ngram 2.
        return Seq2SeqSummarizer(MT5_XLSUM_ID, name="mt5_xlsum", max_input_tokens=512, max_new_tokens=84,
                                 min_new_tokens=0, num_beams=4, no_repeat_ngram_size=2, local_files_only=False)
    if key == "bartpho":
        return Seq2SeqSummarizer(BARTPHO_ID, name="bartpho", max_input_tokens=1024, local_files_only=False)
    if key == "llm":
        return LLMSummarizer(num_sentences)
    if key.startswith("llm:"):
        model = key.split(":", 1)[1]
        summarizer = LLMSummarizer(num_sentences, model=model)
        summarizer.name = key
        return summarizer
    if key.startswith("seq2seq:"):
        return Seq2SeqSummarizer(key.split(":", 1)[1], name=key, local_files_only=False)
    raise ValueError(
        f"Unknown summarizer '{name}'. Choose from {', '.join(AVAILABLE_SYSTEMS)}, "
        "seq2seq:<model path or Hub ID> or llm:<model>."
    )


__all__ = ["AVAILABLE_SYSTEMS", "Summarizer", "build_summarizer"]
