"""Input normalization, hashing, truncation and clause splitting. All functions are pure."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Final

WHITESPACE_PATTERN: Final = re.compile(r"\s+")
# Truncation backs up to the last space only if that keeps at least this share of the limit.
WORD_BOUNDARY_MIN_SHARE: Final = 0.6
TRUNCATION_TRAILING_CHARS: Final = " ,;."
CLAUSE_EDGE_CHARS: Final = " .,;:!?-"
CLAUSE_JOINER: Final = ", "


@dataclass(frozen=True)
class NormalizedInput:
    fields: Mapping[str, str]  # only the scored fields, non-empty, normalized, in scored order
    truncated: tuple[str, ...] = ()
    ignored: tuple[str, ...] = ()

    @property
    def input_hash(self) -> str:
        return input_hash(self.fields)


def clean_text(value: object) -> str:
    composed = unicodedata.normalize("NFC", str(value))
    return WHITESPACE_PATTERN.sub(" ", composed).strip()


def truncate(text: str, max_chars: int) -> tuple[str, bool]:
    """(text cut to at most max_chars at a word boundary where possible, whether it was cut)."""
    if len(text) <= max_chars:
        return text, False
    hard_cut = text[:max_chars]
    last_space = hard_cut.rfind(" ")
    soft_cut = (
        hard_cut[:last_space] if last_space > max_chars * WORD_BOUNDARY_MIN_SHARE else hard_cut
    )
    return soft_cut.rstrip(TRUNCATION_TRAILING_CHARS), True


def normalize_input(
    raw: Mapping[str, object],
    fields: Collection[str],
    max_chars: int,
    skip_keys: Collection[str] = (),
) -> NormalizedInput:
    """Keep the scored fields that have text, cleaned and truncated; record what was cut or
    ignored. Keys in skip_keys (such as the subject id) are neither scored nor reported."""
    cleaned = {
        key: clean_text(value) for key, value in raw.items() if key in fields and value is not None
    }
    cut = {key: truncate(text, max_chars) for key, text in cleaned.items() if text}
    ignored = sorted(key for key in raw if key not in fields and key not in skip_keys)
    return NormalizedInput(
        fields={key: cut[key][0] for key in fields if key in cut},
        truncated=tuple(key for key, (_, was_cut) in cut.items() if was_cut),
        ignored=tuple(ignored),
    )


def input_hash(fields: Mapping[str, str]) -> str:
    blob = json.dumps(dict(fields), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def split_clauses(
    text: str,
    split_regex: str,
    min_chars: int = 3,
    max_clauses: int = 6,
) -> tuple[str, ...]:
    """Deterministic clause split. When there are more than max_clauses, neighbours are merged
    so that every part of the note is still scored."""
    stripped = (
        part.strip(CLAUSE_EDGE_CHARS) for part in re.split(split_regex, text, flags=re.IGNORECASE)
    )
    parts = tuple(part for part in stripped if len(part) >= min_chars)
    if len(parts) <= max_clauses:
        return parts
    size = -(-len(parts) // max_clauses)  # ceiling division
    return tuple(
        CLAUSE_JOINER.join(parts[start : start + size]) for start in range(0, len(parts), size)
    )
