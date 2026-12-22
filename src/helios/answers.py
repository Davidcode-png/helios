"""Deterministic answer normalisation and per-test validators for smoke tests."""

from __future__ import annotations

import re
from collections.abc import Sequence

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_EDGE_CHARS = " \t\r\n\"'`*_"
_INTEGER = re.compile(r"-?\d+")
_STANDALONE_INT = re.compile(r"(?<![\w.])-?\d+(?![\w.])")
_WORD = re.compile(r"[a-z]+")

_YES_WORDS = frozenset({"yes", "y", "true"})
_NO_WORDS = frozenset({"no", "n", "false"})


def normalise_answer(raw: str) -> str:
    """Lowercase, collapse whitespace, drop think blocks, edge quotes/markdown and end punctuation."""
    text = _THINK_BLOCK.sub(" ", raw).lower()
    text = " ".join(text.split())
    previous = None
    while text != previous:
        previous = text
        text = text.strip(_EDGE_CHARS).rstrip(".!?;:, ").strip(_EDGE_CHARS)
    return text


def validate_integer(answer: str, expected: int) -> bool:
    """True when the answer is one integer and it equals ``expected``."""
    normalised = normalise_answer(answer)
    if _INTEGER.fullmatch(normalised):
        return int(normalised) == expected
    numbers = {int(match) for match in _STANDALONE_INT.findall(normalised)}
    return numbers == {expected}


def parse_yes_no(answer: str) -> bool | None:
    """True/False if the answer has yes-words or no-words but not both; None if ambiguous."""
    words = _WORD.findall(normalise_answer(answer))
    says_yes = any(word in _YES_WORDS for word in words)
    says_no = any(word in _NO_WORDS for word in words)
    if says_yes == says_no:
        return None
    return says_yes


def validate_yes_no(answer: str, expected: bool) -> bool:
    """True when the answer unambiguously says yes/no and matches ``expected``."""
    return parse_yes_no(answer) is expected


def validate_choice(answer: str, expected: str, options: Sequence[str]) -> bool:
    """True when the answer mentions ``expected`` (a single-word option) and no other option."""
    if expected not in options:
        raise ValueError(f"expected {expected!r} is not one of {tuple(options)!r}")
    words = set(_WORD.findall(normalise_answer(answer)))
    hits = {option for option in options if option.lower() in words}
    return hits == {expected.lower()}
