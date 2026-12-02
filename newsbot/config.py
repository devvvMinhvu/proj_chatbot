"""Settings loaded from YAML files and environment variables.

Order (later wins):
1. ``configs/default.yaml``
2. files listed in ``NEWSBOT_CONFIG`` (comma-separated) or passed to :func:`load_settings`
3. ``NEWSBOT__section__key=value`` environment variables (values parsed as YAML)

``${VAR}`` and ``${VAR:-default}`` inside strings are replaced from the environment.
"""

from __future__ import annotations

import copy
from functools import lru_cache
import os
from pathlib import Path
import re
from typing import Any

from pydantic import BaseModel, ConfigDict
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
ENV_PREFIX = "NEWSBOT__"
_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Paths(_Section):
    data_root: str
    articles: str
    index_dir: str
    models_dir: str
    eval_dir: str
    reports_dir: str
    hf_cache: str = ""

    def _resolve(self, value: str) -> Path:
        path = Path(value).expanduser()
        if path.is_absolute():
            return path
        root = Path(self.data_root).expanduser()
        if not root.is_absolute():
            root = PROJECT_ROOT / root
        return root / path

    @property
    def root(self) -> Path:
        return self._resolve(".").resolve()

    @property
    def articles_path(self) -> Path:
        path = self._resolve(self.articles)
        if not path.exists() and path.with_name(path.name + ".gz").exists():
            return path.with_name(path.name + ".gz")
        return path

    @property
    def index(self) -> Path:
        return self._resolve(self.index_dir)

    @property
    def models(self) -> Path:
        return self._resolve(self.models_dir)

    @property
    def eval(self) -> Path:
        return self._resolve(self.eval_dir)

    @property
    def reports(self) -> Path:
        return self._resolve(self.reports_dir)

    def resolve(self, value: str) -> Path:
        return self._resolve(value)


class Data(_Section):
    source_labels: dict[str, str] = {}
    category_labels: dict[str, str] = {}
    source_aliases: dict[str, list[str]] = {}    # extra names users type for a publisher ("vne")
    category_aliases: dict[str, list[str]] = {}
    timezone: str = "UTC"
    strip_sapo_from_body: bool = True

    def source_label(self, value: str | None) -> str:
        return self.source_labels.get(value or "", value or "")

    def category_label(self, value: str | None) -> str:
        return self.category_labels.get(value or "", value or "")


class Chunking(_Section):
    max_words: int = 180
    overlap_sentences: int = 1
    min_words: int = 25
    header: str = "{title}\n{sapo}"


class Embedding(_Section):
    model: str
    batch_size: int = 32
    max_length: int = 512
    query_prefix: str = ""
    passage_prefix: str = ""
    dtype: str = "float16"
    trust_remote_code: bool = False


class BM25(_Section):
    tokenizer: str = "syllable"
    bigrams: bool = True
    k1: float = 1.2
    b: float = 0.75


class Retrieval(_Section):
    dense_k: int = 60
    bm25_k: int = 60
    fusion: str = "rrf"
    rrf_k: int = 60
    rerank: bool = True
    rerank_k: int = 40
    final_k: int = 6
    max_chunks_per_article: int = 2


class Reranker(_Section):
    model: str
    batch_size: int = 16
    max_length: int = 512
    dtype: str = "float16"


class LLM(_Section):
    backend: str = "ollama"
    model: str
    host: str = "http://127.0.0.1:11434"
    api_key: str = ""
    temperature: float = 0.2
    max_tokens: int = 900
    num_ctx: int = 8192
    think: bool = False
    keep_alive: str = "30m"
    request_timeout: float = 300


class Router(_Section):
    method: str = "hybrid"          # hybrid (rules + classifier + chat-model vote) | llm (JSON plan from the chat model)
    model: str = ""
    temperature: float = 0.0
    history_turns: int = 6
    list_preview: int = 10
    require_named_filters: bool = True
    min_classify_words: int = 25
    lexicon: str = "configs/lexicon_vi.yaml"
    date_anchor: str = "auto"       # auto | today | newest_article
    classifier_weight: float = 0.5  # share of the embedding classifier in the combined vote
    strong_vote: float = 0.8        # one vote this sure wins when the two disagree
    min_confidence: float = 0.45    # below this the assistant asks what the user meant
    fewshot_examples: int = 8       # labeled examples most similar to the message, shown to the chat model
    c_grid: list[float] = [0.5, 1, 2, 4, 8]


class Answer(_Section):
    max_sources: int = 6
    history_turns: int = 4


class Chat(_Section):
    assistant_name: str = "Trợ lý đọc báo"
    temperature: float = 0.6        # free conversation; grounded answers keep llm.temperature
    narrate_lists: bool = True      # a short spoken-style overview above every article list
    narrate_articles: int = 5       # articles the overview may mention
    followups: int = 3              # suggested next questions after each reply (0 = off)
    history_turns: int = 8


class Summarizer(_Section):
    backend: str = "llm"
    sentences: int = 3
    vit5_model: str = ""
    max_input_words: int = 1200


class Classifier(_Section):
    method: str = "embedding_logreg"
    c_grid: list[float] = [1.0]
    max_iter: int = 2000


class Recommender(_Section):
    history_size: int = 30
    diversity: float = 0.3
    candidate_pool: int = 300


class EvalSet(_Section):
    generator_model: str = ""
    n_items: int = 300
    seed: int = 42
    min_passage_words: int = 60
    max_overlap_with_evidence: float = 0.85
    max_question_passage_overlap: float = 0.6
    unanswerable_fraction: float = 0.15
    near_duplicate_threshold: float = 0.85
    draft_file: str = "qa_draft.jsonl"
    review_file: str = "qa_review.csv"


class RouteSet(_Section):
    generator_model: str = ""       # writes example messages
    labeler_model: str = ""         # labels them independently (another model family)
    n_items: int = 400
    per_call: int = 5               # messages written per generator call
    seed: int = 42
    test_fraction: float = 0.3      # split by topic: test topics are never seen in training
    near_duplicate: float = 0.92    # cosine similarity above which a message is dropped as a repeat
    styles: list[str] = []
    draft_file: str = "route_draft.jsonl"
    review_file: str = "route_review.csv"
    real_file: str = "route_real.csv"   # optional real user messages (always test)
    # The dialog set (draft-routeset --dialog): simulated conversations plus contrast pairs.
    conversations: int = 160
    turns: list[int] = [4, 8]       # min and max user turns per conversation
    contrast_pairs: int = 150
    challenge_rate: float = 0.5     # share of conversation turns given a challenge
    personas: list[str] = []
    challenges: list[str] = []
    contrast: list[list[str]] = []  # pairs of actions easy to confuse
    dialog_draft_file: str = "route_dialog_draft.jsonl"
    dialog_review_file: str = "route_dialog_review.csv"


class Evaluation(_Section):
    k_values: list[int] = [1, 3, 5, 10]
    judge_model: str = ""
    verified_only: bool = True
    retrieval_systems: list[str] = ["bm25", "dense", "hybrid", "hybrid_rerank"]
    qa_limit: int = 0


class Voice(_Section):
    stt_language: str = "vi-VN"
    tts_voice: str = "vi_VN-csa-voice-piper-v3-medium"
    tts_hf_repo: str = ""
    tts_speaker_id: int | None = None
    tts_max_chunk_chars: int = 380
    piper_dir: str = "models/piper"


class UI(_Section):
    title: str = "News assistant"
    list_size: int = 10
    card_preview_chars: int = 220


class Settings(_Section):
    paths: Paths
    data: Data
    chunking: Chunking
    embedding: Embedding
    bm25: BM25
    retrieval: Retrieval
    reranker: Reranker
    llm: LLM
    router: Router
    answer: Answer
    chat: Chat = Chat()
    summarizer: Summarizer
    classifier: Classifier
    recommender: Recommender
    eval_set: EvalSet
    route_set: RouteSet = RouteSet()
    evaluation: Evaluation
    voice: Voice
    ui: UI

    def model_for(self, override: str = "") -> str:
        """An explicitly configured model name, falling back to the chat model."""
        return override or self.llm.model


def _expand_env(value: Any, env: dict[str, str]) -> Any:
    if isinstance(value, str):
        return _ENV_REF.sub(lambda m: env.get(m.group(1)) or (m.group(2) or ""), value)
    if isinstance(value, dict):
        return {key: _expand_env(item, env) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item, env) for item in value]
    return value


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def env_overrides(environ: dict[str, str] | None = None) -> dict[str, Any]:
    """``NEWSBOT__llm__model=qwen3:14b`` -> ``{"llm": {"model": "qwen3:14b"}}``."""
    result: dict[str, Any] = {}
    for name, raw in (environ if environ is not None else os.environ).items():
        if not name.startswith(ENV_PREFIX):
            continue
        keys = [part.lower() for part in name[len(ENV_PREFIX):].split("__") if part]
        if not keys:
            continue
        node = result
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        try:
            node[keys[-1]] = yaml.safe_load(raw)
        except yaml.YAMLError:
            node[keys[-1]] = raw
    return result


def _read_yaml(path: Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_settings(*extra_files: str | Path, environ: dict[str, str] | None = None) -> Settings:
    env = dict(os.environ if environ is None else environ)
    merged = _read_yaml(DEFAULT_CONFIG)
    files = [*(f for f in env.get("NEWSBOT_CONFIG", "").split(",") if f.strip()), *extra_files]
    for file in files:
        path = Path(str(file).strip())
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        merged = deep_merge(merged, _read_yaml(path))
    merged = deep_merge(merged, env_overrides(env))
    return Settings.model_validate(_expand_env(merged, env))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings (call ``get_settings.cache_clear()`` after changing the environment)."""
    settings = load_settings()
    if settings.paths.hf_cache:
        os.environ.setdefault("HF_HOME", settings.paths.hf_cache)
    return settings
