"""SQLAlchemy engine, ORM models, and automatic schema initialization."""

from __future__ import annotations

from functools import lru_cache
import json
from typing import Any

from sqlalchemy import Column, DateTime, Index, Integer, String, Text, create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker

from config import CHUNK_METADATA_PATH, DATA_DIR, DATABASE_URL, NEWS_DB_PATH

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=False,
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)

Base = declarative_base()


class Article(Base):
    """News article stored in SQLite and indexed into FAISS."""

    __tablename__ = "articles"

    id = Column(String(100), primary_key=True)
    source = Column(String(100), nullable=True)
    category = Column(String(100), nullable=True)
    split = Column(String(50), nullable=True)
    title = Column(Text, nullable=True)
    url = Column(Text, nullable=True)
    body = Column(Text, nullable=True)
    sapo = Column(Text, nullable=True)
    published_at = Column(DateTime, nullable=True)

    __table_args__ = (
        Index("idx_articles_category", "category"),
        Index("idx_articles_source", "source"),
        Index("idx_articles_published_at", "published_at"),
    )


class ArticleChunk(Base):
    """Chunked article passage linked to its FAISS vector_id."""

    __tablename__ = "article_chunks"

    vector_id = Column(Integer, primary_key=True, autoincrement=False)
    article_id = Column(String(100), index=True, nullable=False)
    chunk_id = Column(Integer, nullable=False)
    text = Column(Text, nullable=False)


def migrate_chunks_from_json(connection=None) -> int:
    """Populate article_chunks from CHUNK_METADATA_PATH once when the table is empty."""
    if connection is None:
        Base.metadata.create_all(bind=engine)
        with engine.begin() as conn:
            return migrate_chunks_from_json(conn)

    existing_count = connection.execute(text("SELECT COUNT(*) FROM article_chunks")).scalar() or 0
    if existing_count > 0 or not CHUNK_METADATA_PATH.exists():
        return 0

    with CHUNK_METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    if not isinstance(metadata, list) or not metadata:
        return 0

    insert_stmt = text(
        "INSERT INTO article_chunks (vector_id, article_id, chunk_id, text) "
        "VALUES (:vector_id, :article_id, :chunk_id, :text)"
    )
    batch: list[dict[str, Any]] = []
    inserted = 0
    for item in metadata:
        if not isinstance(item, dict):
            continue
        batch.append(
            {
                "vector_id": int(item["vector_id"]),
                "article_id": str(item.get("article_id") or ""),
                "chunk_id": int(item.get("chunk_id", 0)),
                "text": str(item.get("text") or ""),
            }
        )
        if len(batch) >= 5000:
            connection.execute(insert_stmt, batch)
            inserted += len(batch)
            batch.clear()

    if batch:
        connection.execute(insert_stmt, batch)
        inserted += len(batch)

    return inserted


def rebuild_fts_index(connection=None) -> None:
    """Create and repopulate the FTS5 virtual table from articles."""
    fts_ddl = (
        "CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts USING fts5("
        "id UNINDEXED, title, sapo, body, tokenize='unicode61 remove_diacritics 2'"
        ")"
    )
    if connection is None:
        with engine.begin() as conn:
            rebuild_fts_index(conn)
        return

    connection.execute(text(fts_ddl))
    connection.execute(text("DELETE FROM articles_fts"))
    connection.execute(
        text(
            "INSERT INTO articles_fts (id, title, sapo, body) "
            "SELECT id, COALESCE(title, ''), COALESCE(sapo, ''), COALESCE(body, '') FROM articles"
        )
    )


def init_db() -> None:
    """Create tables if needed and migrate legacy schemas in-place."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)

    inspector = inspect(engine)
    existing_columns = {column["name"] for column in inspector.get_columns("articles")}

    with engine.begin() as connection:
        if "published_at" not in existing_columns:
            connection.execute(text("ALTER TABLE articles ADD COLUMN published_at DATETIME"))

        connection.execute(text("CREATE INDEX IF NOT EXISTS idx_articles_category ON articles (category)"))
        connection.execute(text("CREATE INDEX IF NOT EXISTS idx_articles_source ON articles (source)"))
        connection.execute(text("CREATE INDEX IF NOT EXISTS idx_articles_published_at ON articles (published_at)"))
        connection.execute(text("CREATE INDEX IF NOT EXISTS idx_article_chunks_article_id ON article_chunks (article_id)"))
        connection.execute(
            text(
                "CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts USING fts5("
                "id UNINDEXED, title, sapo, body, tokenize='unicode61 remove_diacritics 2'"
                ")"
            )
        )
        article_count = connection.execute(text("SELECT COUNT(*) FROM articles")).scalar() or 0
        fts_count = connection.execute(text("SELECT COUNT(*) FROM articles_fts")).scalar() or 0
        if fts_count != article_count:
            rebuild_fts_index(connection)
        migrate_chunks_from_json(connection)


@lru_cache(maxsize=1)
def ensure_db_initialized() -> None:
    """Run init_db() at most once per process before database queries."""
    init_db()


if __name__ == "__main__":
    init_db()
    print(f"Database initialized and migrated: {NEWS_DB_PATH}")
