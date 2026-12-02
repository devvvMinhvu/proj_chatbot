"""The details of a request that are stated in so many words, read by rules.

Article numbers ("bài 2", "bài 1 và bài 3"), the open article ("bài này"), publishers and categories,
time ("tuần trước", "3 ngày qua"), a count ("5 bài"), a summary length ("2 câu"), "more of the
same" and "only narrow the previous request". A filter can only come from words in the message,
so nothing is invented.

Nothing here names the data: publishers and categories are the values found in the articles, matched
by their value, display name and optional aliases from the settings. The Vietnamese words live in
``configs/lexicon_vi.yaml``.
"""

from __future__ import annotations

from calendar import monthrange
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
import re
from typing import Any

import yaml

from newsbot.config import PROJECT_ROOT, Settings
from newsbot.text import fold, nfc

_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)

# Placeholders the action classifier sees instead of the stated details, so it learns the
# shape of a request rather than the particular publisher, date or number.
TAG_SOURCE, TAG_CATEGORY, TAG_TIME, TAG_ARTICLE, TAG_NUMBER = "<báo>", "<chuyên mục>", "<thời gian>", "<bài>", "<số>"


@dataclass
class Slots:
    article_refs: list[int] = field(default_factory=list)
    use_open_article: bool = False
    sources: list[str] = field(default_factory=list)
    exclude_sources: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    date_from: str | None = None
    date_to: str | None = None
    count: int | None = None
    summary_sentences: int | None = None
    more: bool = False
    refine: bool = False
    topic: str = ""                      # the words left once details and filler are removed
    masked: str = ""                     # the message with details replaced by placeholders

    @property
    def has_filters(self) -> bool:
        return bool(self.sources or self.exclude_sources or self.categories or self.date_from or self.date_to)


@lru_cache(maxsize=4)
def load_lexicon(path: str) -> dict[str, Any]:
    file = Path(path)
    if not file.is_absolute():
        file = PROJECT_ROOT / file
    with file.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _number(token: str) -> int | None:
    return int(token) if token.isdigit() and len(token) <= 4 else None


class SlotReader:
    """Reads :class:`Slots` from one message. Built once per assistant from the data's values."""

    def __init__(self, settings: Settings, sources: list[str], categories: list[str]) -> None:
        self.settings = settings
        self.lex = load_lexicon(settings.router.lexicon)
        data = settings.data
        self.source_names = {
            value: self._names(value, data.source_label(value), data.source_aliases.get(value, []))
            for value in sources
        }
        self.category_names = {
            value: self._names(value, data.category_label(value), data.category_aliases.get(value, []))
            for value in categories
        }

    @staticmethod
    def _names(value: str, label: str, aliases: list[str]) -> list[list[str]]:
        names: set[tuple[str, ...]] = set()
        for name in (value, label, *aliases):
            tokens = [fold(t) for t in _TOKEN.findall(nfc(name))]
            if tokens:
                names.add(tuple(tokens))
                names.add(("".join(tokens),))     # "tuoitre", "dantri"
        return sorted((list(n) for n in names), key=len, reverse=True)

    # --- matching helpers ---------------------------------------------------------------

    def _phrases(self, key: str, accentless: bool) -> list[list[str]]:
        out = []
        for phrase in self.lex.get(key, []) or []:
            tokens = [(fold(t) if accentless else nfc(t).casefold()) for t in _TOKEN.findall(nfc(str(phrase)))]
            if tokens:
                out.append(tokens)
        return sorted(out, key=len, reverse=True)

    @staticmethod
    def _find(keys: list[str], phrase: list[str], used: list[bool] | None = None) -> list[int]:
        n = len(phrase)
        return [i for i in range(len(keys) - n + 1)
                if keys[i:i + n] == phrase and (used is None or not any(used[i:i + n]))]

    def _preceded_by(self, keys: list[str], start: int, phrases: list[list[str]], window: int = 2) -> tuple[int, int] | None:
        """The (begin, end) of a phrase ending at most ``window`` tokens before ``start``."""
        for phrase in phrases:
            for end in range(start, max(0, start - window) - 1, -1):
                begin = end - len(phrase)
                if begin >= 0 and keys[begin:end] == phrase:
                    return begin, end
        return None

    def refers_back(self, message: str) -> bool:
        """Does the message point at something said earlier ("nó", "vụ đó", "còn ... thì sao")?"""
        raw = _TOKEN.findall(nfc(message))
        folded = [fold(t) for t in raw]
        accentless = all(f == t.casefold() for f, t in zip(folded, raw))
        keys = folded if accentless else [t.casefold() for t in raw]
        return any(self._find(keys, p) for p in self._phrases("refers_back", accentless))

    # --- the reading -----------------------------------------------------------------------

    def read(self, message: str, *, today: date, n_items: int = 0) -> Slots:
        raw = _TOKEN.findall(nfc(message))
        folded = [fold(t) for t in raw]
        accentless = all(f == t.casefold() for f, t in zip(folded, raw))
        keys = folded if accentless else [t.casefold() for t in raw]
        used: list[bool] = [False] * len(raw)
        tags: dict[int, str] = {}           # span start -> placeholder
        slots = Slots()
        negation = self._phrases("negation", accentless)

        def take(start: int, length: int, tag: str) -> None:
            for i in range(start, start + length):
                used[i] = True
            tags[start] = tag

        # Publishers anywhere; categories only after a cue word ("tin thể thao"), else they are a topic.
        for value, names in self.source_names.items():
            for name in names:
                for start in self._find(folded, name, used):
                    excluded = self._preceded_by(keys, start, negation, window=3)
                    if excluded:
                        for i in range(*excluded):
                            used[i] = True
                    target = slots.exclude_sources if excluded else slots.sources
                    if value not in target:
                        target.append(value)
                    take(start, len(name), TAG_SOURCE)
        cues = self._phrases("category_cues", accentless)
        for value, names in self.category_names.items():
            for name in names:
                for start in self._find(folded, name, used):
                    if self._preceded_by(keys, start, cues):
                        if value not in slots.categories:
                            slots.categories.append(value)
                        take(start, len(name), TAG_CATEGORY)

        self._read_time(keys, used, take, slots, today, accentless)
        self._read_articles(keys, used, take, slots, n_items, accentless, negation)
        self._read_counts(keys, used, take, slots, accentless)

        slots.more = any(self._find(keys, p) for p in self._phrases("more", accentless))
        slots.refine = any(self._find(keys, p) for p in self._phrases("refine", accentless))

        filler = {tuple(p) for p in self._phrases("filler", accentless)}
        topic = [raw[i] for i in range(len(raw))
                 if not used[i] and re.match(r"\w", raw[i]) and (keys[i],) not in filler]
        slots.topic = " ".join(topic)
        masked, i = [], 0
        while i < len(raw):
            if i in tags:
                masked.append(tags[i])
                i += 1
                while i < len(raw) and used[i] and i not in tags:
                    i += 1
                continue
            if not used[i]:
                masked.append(TAG_NUMBER if raw[i].isdigit() else raw[i])
            i += 1
        slots.masked = " ".join(masked)
        return slots

    def _read_time(self, keys, used, take, slots: Slots, today: date, accentless: bool) -> None:
        for rule in self.lex.get("time", []) or []:
            for phrase in self._phrases_of(rule.get("phrases", []), accentless):
                for start in self._find(keys, phrase, used):
                    slots.date_from, slots.date_to = _window(today, rule["unit"], int(rule.get("offset", 0)))
                    take(start, len(phrase), TAG_TIME)
        last = self.lex.get("last_n") or {}
        units = {(fold(k) if accentless else nfc(k).casefold()): v for k, v in (last.get("units") or {}).items()}
        tails = self._phrases_of(last.get("words", []), accentless)
        for i in range(len(keys) - 2):
            n = _number(keys[i])
            if n is None or keys[i + 1] not in units or used[i]:
                continue
            for tail in tails:
                if keys[i + 2:i + 2 + len(tail)] == tail:
                    unit = units[keys[i + 1]]
                    days = n * {"day": 1, "week": 7, "month": 30}[unit]
                    slots.date_from, slots.date_to = (today - timedelta(days=days)).isoformat(), today.isoformat()
                    take(i, 2 + len(tail), TAG_TIME)
                    break

    def _phrases_of(self, phrases, accentless: bool) -> list[list[str]]:
        out = [[(fold(t) if accentless else nfc(t).casefold()) for t in _TOKEN.findall(nfc(str(p)))] for p in phrases]
        return sorted((p for p in out if p), key=len, reverse=True)

    def _read_articles(self, keys, used, take, slots: Slots, n_items: int, accentless: bool, negation) -> None:
        for phrase in self._phrases("open_article", accentless):
            for start in self._find(keys, phrase, used):
                slots.use_open_article = True
                take(start, len(phrase), TAG_ARTICLE)
        nouns = self._phrases("article_word", accentless)
        joiners = {tuple(p) for p in self._phrases("joiners", accentless)}  # one-token joiners only
        ordinals = sorted(
            ((self._phrases_of([k], accentless)[0], int(v)) for k, v in (self.lex.get("ordinals") or {}).items()),
            key=lambda kv: len(kv[0]), reverse=True,
        )
        skip = {fold("số"), nfc("số").casefold(), fold("thứ"), nfc("thứ").casefold()}
        refs, dropped = [], []
        i = 0
        while i < len(keys):
            noun = next((p for p in nouns if keys[i:i + len(p)] == p and not any(used[i:i + len(p)])), None)
            if noun is None:
                i += 1
                continue
            start, j = i, i + len(noun)
            found: list[int] = []
            for phrase, value in ordinals:          # "bài đầu tiên", "bài cuối"
                if keys[j:j + len(phrase)] == phrase:
                    found.append(value if value > 0 else max(n_items, 1))
                    j += len(phrase)
                    break
            else:
                while j < len(keys):
                    if keys[j] in skip:
                        j += 1
                        continue
                    n = _number(keys[j])
                    if n is not None and not used[j]:
                        found.append(n)
                        j += 1
                        continue
                    # "bài 1 và 3" continues the group; "bài 1 và bài 3" starts a new one (own negation)
                    if (keys[j],) in joiners and found and j + 1 < len(keys) and _number(keys[j + 1]) is not None:
                        j += 1
                        continue
                    break
            if found:
                negated = self._preceded_by(keys, start, negation)
                (dropped if negated else refs).extend(found)
                if negated:
                    for k in range(*negated):
                        used[k] = True
                take(start, j - start, TAG_ARTICLE)
                i = j
            else:
                i += 1
        slots.article_refs = [r for r in dict.fromkeys(refs) if r > 0 and r not in dropped]

    def _read_counts(self, keys, used, take, slots: Slots, accentless: bool) -> None:
        count_nouns = {tuple(p) for p in self._phrases("count_nouns", accentless)}
        sentence_nouns = {tuple(p) for p in self._phrases("sentence_nouns", accentless)}
        for i in range(len(keys) - 1):
            n = _number(keys[i])
            if n is None or used[i]:
                continue
            if (keys[i + 1],) in count_nouns:
                slots.count = n
                take(i, 2, TAG_NUMBER)
            elif (keys[i + 1],) in sentence_nouns:
                slots.summary_sentences = n
                take(i, 2, TAG_NUMBER)


def _window(today: date, unit: str, offset: int) -> tuple[str, str]:
    if unit == "day":
        day = today + timedelta(days=offset)
        return day.isoformat(), day.isoformat()
    if unit == "week":
        start = today - timedelta(days=today.weekday()) + timedelta(weeks=offset)
        end = start + timedelta(days=6)
        return start.isoformat(), (min(end, today) if offset == 0 else end).isoformat()
    if unit == "month":
        year, month = today.year, today.month + offset
        while month < 1:
            year, month = year - 1, month + 12
        start = date(year, month, 1)
        end = date(year, month, monthrange(year, month)[1])
        return start.isoformat(), (min(end, today) if offset == 0 else end).isoformat()
    raise ValueError(f"unknown time unit {unit!r}")
