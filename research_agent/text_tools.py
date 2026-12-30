"""Text statistics, extractive summarising and a current-date tool."""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone

from langchain_core.tools import tool

_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "of", "at", "by", "for",
    "with", "to", "in", "on", "is", "are", "was", "were", "be", "been",
    "it", "its", "this", "that", "as", "from", "has", "have", "had",
    "not", "no", "so", "than", "then", "there", "their", "they", "we",
    "you", "i", "he", "she", "his", "her", "our", "your", "will", "can",
}


def split_sentences(text: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE_RE.split((text or "").strip())]
    return [part for part in parts if part]


def text_stats(text: str) -> dict:
    """Return basic counts for a piece of text."""
    words = _WORD_RE.findall(text or "")
    sentences = split_sentences(text or "")
    characters = len(text or "")
    reading_minutes = len(words) / 200 if words else 0.0
    return {
        "characters": characters,
        "words": len(words),
        "sentences": len(sentences),
        "average_words_per_sentence": round(len(words) / len(sentences), 1) if sentences else 0.0,
        "reading_time_minutes": round(reading_minutes, 2),
    }


def summarise(text: str, max_sentences: int = 3) -> str:
    """Extractive summary: keep the sentences with the most frequent key words.

    This is a simple frequency scorer, not a language model. It keeps the
    original sentence order so the result still reads naturally.
    """
    sentences = split_sentences(text or "")
    if not sentences:
        return ""
    if len(sentences) <= max_sentences:
        return " ".join(sentences)
    frequencies = Counter(
        word.lower()
        for word in _WORD_RE.findall(text)
        if word.lower() not in _STOPWORDS and len(word) > 2
    )
    scored = []
    for index, sentence in enumerate(sentences):
        words = [w.lower() for w in _WORD_RE.findall(sentence)]
        score = sum(frequencies.get(word, 0) for word in words)
        score = score / max(len(words), 1)
        scored.append((score, index, sentence))
    best = sorted(scored, reverse=True)[:max_sentences]
    best.sort(key=lambda item: item[1])
    return " ".join(sentence for _, _, sentence in best)


@tool
def text_statistics(text: str) -> str:
    """Count words, sentences and characters in text and estimate reading time."""
    stats = text_stats(text)
    return (
        f"Words: {stats['words']}, sentences: {stats['sentences']}, "
        f"characters: {stats['characters']}, "
        f"average words per sentence: {stats['average_words_per_sentence']}, "
        f"reading time: about {stats['reading_time_minutes']} minutes."
    )


@tool
def summarise_text(text: str, max_sentences: int = 3) -> str:
    """Summarise a longer text down to a few key sentences (extractive)."""
    summary = summarise(text, max_sentences=max(1, min(int(max_sentences), 10)))
    return summary or "Nothing to summarise."


@tool
def current_datetime(timezone_name: str = "UTC") -> str:
    """Return the current date and time, optionally in an IANA timezone.

    Examples: 'UTC', 'Asia/Karachi', 'Europe/London'. Falls back to UTC
    with a note if the timezone name is not recognised.
    """
    name = (timezone_name or "UTC").strip() or "UTC"
    note = ""
    tz = timezone.utc
    if name.upper() != "UTC":
        try:
            from zoneinfo import ZoneInfo

            tz = ZoneInfo(name)
        except Exception:
            note = f" (timezone {name!r} not recognised, showing UTC)"
            name = "UTC"
    now = datetime.now(tz)
    return now.strftime(f"%A %d %B %Y, %H:%M:%S {name}") + note
