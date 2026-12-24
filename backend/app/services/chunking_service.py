"""Text cleaning and token-aware overlapping chunking service."""

from dataclasses import dataclass
import math
import re

from app.services.extraction_service import ExtractedSection

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200d\ufeff]")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\n([A-Za-z])")
_INLINE_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_TOKEN_UNIT_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class ChunkItem:
    """Single cleaned text chunk with consistent order and page/slide reference."""

    chunk_index: int
    page_number: int | None
    content: str
    token_count: int


def clean_text(raw_text: str) -> str:
    """Normalize line endings, remove control characters, and collapse redundant whitespace."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = _CONTROL_CHARS_RE.sub("", text)
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)

    lines = [_INLINE_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def count_tokens(text: str) -> int:
    """Estimate subword token count deterministically without external network calls."""
    if not text or not text.strip():
        return 0

    total = 0
    for token in _TOKEN_UNIT_RE.findall(text):
        length = len(token)
        if length <= 5:
            total += 1
        else:
            total += math.ceil(length / 5)
    return total


def _split_oversized_unit(unit_text: str, max_tokens: int) -> list[str]:
    """Split a long paragraph into sentence or word-window pieces within `max_tokens`."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(unit_text) if s.strip()]
    if len(sentences) <= 1:
        words = unit_text.split()
        pieces: list[str] = []
        current_words: list[str] = []
        current_tokens = 0
        for word in words:
            w_tokens = count_tokens(word)
            if current_words and current_tokens + w_tokens > max_tokens:
                pieces.append(" ".join(current_words))
                current_words = [word]
                current_tokens = w_tokens
            else:
                current_words.append(word)
                current_tokens += w_tokens
        if current_words:
            pieces.append(" ".join(current_words))
        return pieces

    pieces = []
    current_parts: list[str] = []
    current_tokens = 0
    for sent in sentences:
        s_tokens = count_tokens(sent)
        if s_tokens > max_tokens:
            if current_parts:
                pieces.append(" ".join(current_parts))
                current_parts = []
                current_tokens = 0
            pieces.extend(_split_oversized_unit(sent, max_tokens))
            continue

        if current_parts and current_tokens + s_tokens > max_tokens:
            pieces.append(" ".join(current_parts))
            current_parts = [sent]
            current_tokens = s_tokens
        else:
            current_parts.append(sent)
            current_tokens += s_tokens

    if current_parts:
        pieces.append(" ".join(current_parts))
    return pieces


@dataclass(frozen=True)
class _TextUnit:
    text: str
    page_number: int | None
    tokens: int


def _sections_to_units(sections: list[ExtractedSection], max_unit_tokens: int) -> list[_TextUnit]:
    units: list[_TextUnit] = []
    for section in sections:
        cleaned = clean_text(section.text)
        if not cleaned:
            continue

        paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
        for para in paragraphs:
            para_tokens = count_tokens(para)
            if para_tokens <= max_unit_tokens:
                units.append(_TextUnit(text=para, page_number=section.page_number, tokens=para_tokens))
            else:
                for piece in _split_oversized_unit(para, max_unit_tokens):
                    p_tokens = count_tokens(piece)
                    if p_tokens > 0:
                        units.append(_TextUnit(text=piece, page_number=section.page_number, tokens=p_tokens))
    return units


def chunk_sections(
    sections: list[ExtractedSection],
    target_tokens: int = 800,
    overlap_tokens: int = 150,
) -> list[ChunkItem]:
    """Split extracted sections into ordered ~800-token chunks with ~150-token overlap."""
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive.")
    if overlap_tokens < 0 or overlap_tokens >= target_tokens:
        raise ValueError("overlap_tokens must be >= 0 and less than target_tokens.")

    max_unit_tokens = max(50, target_tokens // 2)
    units = _sections_to_units(sections, max_unit_tokens=max_unit_tokens)
    if not units:
        return []

    chunks: list[ChunkItem] = []
    idx = 0
    chunk_index = 0

    while idx < len(units):
        current_units: list[_TextUnit] = []
        current_tokens = 0
        cursor = idx

        while cursor < len(units):
            unit = units[cursor]
            if current_units and current_tokens + unit.tokens > target_tokens:
                break
            current_units.append(unit)
            current_tokens += unit.tokens
            cursor += 1

        content = "\n\n".join(u.text for u in current_units).strip()
        if content:
            page_number = next((u.page_number for u in current_units if u.page_number is not None), None)
            chunks.append(
                ChunkItem(
                    chunk_index=chunk_index,
                    page_number=page_number,
                    content=content,
                    token_count=count_tokens(content),
                )
            )
            chunk_index += 1

        if cursor >= len(units):
            break

        # Walk backward from cursor to retain ~overlap_tokens for the next chunk
        overlap_acc = 0
        next_idx = cursor
        while next_idx > idx + 1 and overlap_acc < overlap_tokens:
            candidate = units[next_idx - 1]
            if overlap_acc + candidate.tokens > overlap_tokens and overlap_acc > 0:
                break
            overlap_acc += candidate.tokens
            next_idx -= 1

        idx = next_idx if next_idx > idx else cursor

    return chunks
