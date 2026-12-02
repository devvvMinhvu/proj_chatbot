"""The article collection, loaded from the crawler's JSONL into memory."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
import gzip
import json
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd

from newsbot.config import Settings, get_settings
from newsbot.eval.summ_datasets import strip_reference_from_document


@dataclass(frozen=True)
class Filters:
    """Restrictions any list or search can carry. Empty means "no restriction"."""

    sources: tuple[str, ...] = ()
    exclude_sources: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    date_from: date | None = None
    date_to: date | None = None
    exclude_ids: tuple[str, ...] = ()

    def is_empty(self) -> bool:
        return not (self.sources or self.exclude_sources or self.categories or self.date_from or self.date_to or self.exclude_ids)


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig")
    return path.open("r", encoding="utf-8-sig")


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with _open_text(Path(path)) as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if isinstance(row, dict):
                    yield row


class Corpus:
    def __init__(self, frame: pd.DataFrame, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.df = frame.reset_index(drop=True)
        self._pos = {aid: i for i, aid in enumerate(self.df["id"])}

    # --- loading ------------------------------------------------------------------

    @classmethod
    def from_records(cls, rows: Iterable[dict[str, Any]], settings: Settings | None = None) -> "Corpus":
        settings = settings or get_settings()
        tz = settings.data.timezone
        records = []
        seen: set[str] = set()
        for row in rows:
            aid = str(row.get("id") or "").strip()
            if not aid or aid in seen:
                continue
            seen.add(aid)
            title = str(row.get("title") or "").strip()
            sapo = str(row.get("sapo") or "").strip()
            body = str(row.get("body") or "").strip()
            if settings.data.strip_sapo_from_body and sapo and body:
                stripped, removed = strip_reference_from_document(body, sapo)
                if removed and stripped.strip():
                    body = stripped
            if not (title or body):
                continue
            records.append(
                {
                    "id": aid,
                    "source": str(row.get("source") or "").strip(),
                    "category": str(row.get("category") or "").strip(),
                    "title": title,
                    "sapo": sapo,
                    "body": body,
                    "url": str(row.get("url") or "").strip(),
                    "published_at": row.get("published_at"),
                }
            )
        frame = pd.DataFrame.from_records(
            records, columns=["id", "source", "category", "title", "sapo", "body", "url", "published_at"]
        )
        published = pd.to_datetime(frame["published_at"], errors="coerce", utc=True)
        frame["published_at"] = published.dt.tz_convert(tz)
        return cls(frame, settings)

    @classmethod
    def load(cls, path: Path | None = None, settings: Settings | None = None) -> "Corpus":
        settings = settings or get_settings()
        path = Path(path) if path else settings.paths.articles_path
        if not path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy dữ liệu bài báo: {path}. Đặt news.jsonl vào {settings.paths.root} "
                "hoặc đặt NEWSBOT_DATA_ROOT."
            )
        return cls.from_records(iter_jsonl(path), settings)

    # --- lookups -----------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.df)

    def position(self, article_id: str) -> int | None:
        return self._pos.get(str(article_id))

    def get(self, article_id: str) -> dict[str, Any] | None:
        pos = self.position(article_id)
        return self.record(pos) if pos is not None else None

    def record(self, pos: int) -> dict[str, Any]:
        row = self.df.iloc[pos]
        published = row["published_at"]
        has_date = not pd.isna(published)
        return {
            "article_id": row["id"],
            "source": row["source"],
            "source_label": self.settings.data.source_label(row["source"]),
            "category": row["category"],
            "category_label": self.settings.data.category_label(row["category"]),
            "title": row["title"],
            "sapo": row["sapo"],
            "body": row["body"],
            "url": row["url"],
            "published_at": published.isoformat() if has_date else "",
            "published_display": published.strftime("%d/%m/%Y %H:%M") if has_date else "",
        }

    def card(self, pos: int) -> dict[str, Any]:
        """A record without the body, for lists and UI cards."""
        record = self.record(pos)
        record.pop("body", None)
        return record

    def sources(self) -> list[str]:
        return sorted(v for v in self.df["source"].dropna().unique() if v)

    def categories(self) -> list[str]:
        return sorted(v for v in self.df["category"].dropna().unique() if v)

    def date_range(self) -> tuple[date | None, date | None]:
        dates = self.df["published_at"].dropna()
        if dates.empty:
            return None, None
        return dates.min().date(), dates.max().date()

    # --- filtering ----------------------------------------------------------------

    def mask(self, filters: Filters | None) -> pd.Series:
        df = self.df
        keep = pd.Series(True, index=df.index)
        if not filters:
            return keep
        if filters.sources:
            keep &= df["source"].isin(filters.sources)
        if filters.exclude_sources:
            keep &= ~df["source"].isin(filters.exclude_sources)
        if filters.categories:
            keep &= df["category"].isin(filters.categories)
        tz = self.settings.data.timezone
        if filters.date_from:
            start = pd.Timestamp(datetime.combine(filters.date_from, time.min), tz=tz)
            keep &= df["published_at"] >= start
        if filters.date_to:
            end = pd.Timestamp(datetime.combine(filters.date_to, time.max), tz=tz)
            keep &= df["published_at"] <= end
        if filters.exclude_ids:
            keep &= ~df["id"].isin(filters.exclude_ids)
        return keep

    def latest(self, filters: Filters | None = None, limit: int = 10) -> list[dict[str, Any]]:
        selected = self.df[self.mask(filters) & self.df["published_at"].notna()]
        positions = selected.sort_values("published_at", ascending=False).index[:limit]
        return [self.card(int(p)) for p in positions]

    def count(self, filters: Filters | None = None) -> int:
        return int(self.mask(filters).sum())
