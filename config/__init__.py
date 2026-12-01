"""Centralized paths and runtime settings for proj_chatbot."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

NEWS_JSONL_PATH = DATA_DIR / "news.jsonl"
NEWS_DB_PATH = DATA_DIR / "news.db"
DATABASE_URL = f"sqlite:///{NEWS_DB_PATH.as_posix()}"

VECTOR_DB_DIR = DATA_DIR / "vector_db"
FAISS_INDEX_PATH = VECTOR_DB_DIR / "news.index"
CHUNK_METADATA_PATH = VECTOR_DB_DIR / "chunk_metadata.json"
PIPER_MODELS_DIR = MODELS_DIR / "piper"

INTENT_DATASET_PATH = DATA_DIR / "intent_dataset.csv"
INTENT_MODEL_PATH = DATA_DIR / "intent_classifier.joblib"
TEXT_CLASSIFIER_MODEL_PATH = DATA_DIR / "text_classifier.joblib"
#: Fine-tuned PhoBERT topic classifier (python -m nlp.train_phobert_classifier).
PHOBERT_TOPIC_MODEL_DIR = MODELS_DIR / "phobert_topic_classifier"

PHOBERT_MODEL_DIR = MODELS_DIR / "phobert"
VIT5_MODEL_DIR = MODELS_DIR / "vit5_summarization"

DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "sailor2:1b")
FALLBACK_LLM_MODELS = (
    DEFAULT_LLM_MODEL,
    "sailor2:latest",
    "vigpt:latest",
    "ura-llama:latest",
)

DEFAULT_TTS_VOICE = os.getenv("TTS_VOICE", "vi_VN-csa-voice-piper-v3-medium")
DEFAULT_TTS_HF_REPO = os.getenv("TTS_HF_REPO", "CakeByVPBank/piper-pgl-v4-vi_VN-version39_epoch39")
DEFAULT_TTS_SPEAKER_ID = int(os.getenv("TTS_SPEAKER_ID", "1"))
DEFAULT_TTS_MAX_CHUNK_CHARS = 380

#: Display labels for the database's publisher and category values. The turn
#: parser recognises a publisher or category by its value or its label.
SOURCE_DISPLAY = {
    "vnexpress": "VnExpress",
    "tuoitre": "Tuổi Trẻ",
    "tienphong": "Tiền Phong",
}
CATEGORY_DISPLAY = {
    "news": "Thời sự",
    "economy": "Kinh tế",
    "tech": "Công nghệ",
    "entertainment": "Giải trí",
    "sports": "Thể thao",
}

VOICE_SAMPLE_RATE = 16000
VOICE_VAD_RMS_THRESHOLD = float(os.getenv("VOICE_VAD_RMS_THRESHOLD", "450"))
VOICE_END_SILENCE_SECONDS = float(os.getenv("VOICE_END_SILENCE_SECONDS", "1.6"))
VOICE_MIN_SPEECH_SECONDS = float(os.getenv("VOICE_MIN_SPEECH_SECONDS", "0.35"))
VOICE_MAX_UTTERANCE_SECONDS = float(os.getenv("VOICE_MAX_UTTERANCE_SECONDS", "20.0"))
VOICE_PRE_ROLL_FRAMES = int(os.getenv("VOICE_PRE_ROLL_FRAMES", "12"))
VOICE_TRAILING_SILENCE_KEEP_SECONDS = 0.25
# Server-side STUN lets aiortc discover its public address, which only matters
# when the server is remote (behind NAT) from the browser. Locally it adds a 5 s
# STUN timeout on every connection, so it is off unless explicitly enabled.
VOICE_SERVER_USE_STUN = os.getenv("VOICE_SERVER_USE_STUN", "0").strip().lower() in ("1", "true", "yes")
# Seconds the hands-free mic may stay "on but not playing" before the
# WebRTC component is remounted to recover from a stuck reconnect. The first
# connection after server start takes up to ~10 s (warm-up), later ones ~1 s.
VOICE_RECONNECT_TIMEOUT_SECONDS = float(os.getenv("VOICE_RECONNECT_TIMEOUT_SECONDS", "12"))
