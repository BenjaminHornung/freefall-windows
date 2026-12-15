"""German + English deterministic fast-lane parser (zero LLM tokens).

`parse_fastlane` maps short, single-step voice commands to ready-to-run
Freefall micro-program lines or workspace/window operations. Risky or
irreversible verbs are always rejected (`None`), as are multi-clause,
question, or unrecognised utterances, so those take the full safety / reflex /
Main Brain path instead.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Risky/irreversible verbs from the Skyfall spec. Matching is deliberately
# inflection- and compound-tolerant (see `_RISKY_RE`) so "Lösche", "sendet",
# "gelöscht", "deleted", "versenden" etc. can never slip into the fast lane.
RISKY_VERBS: frozenset[str] = frozenset(
    {
        "senden", "abschicken", "send", "submit",
        "löschen", "entfernen", "delete", "remove",
        "format", "formatieren", "kaufen", "bestellen", "bezahlen",
        "buy", "purchase", "pay",
        "herunterfahren", "neustarten", "shutdown", "reboot", "restart",
        "sperren", "lock", "abmelden", "sign out",
        "uninstall", "deinstallieren",
    }
)

_RISKY_RE = re.compile(
    r"\b(?:"
    r"\w*send\w*|\w*schick\w*|submit\w*"
    r"|\w*loesch\w*|\w*entfern\w*|delet\w*|remov\w*"
    r"|format\w*"
    r"|\w*kauf\w*|bestell\w*|\w*bezahl\w*|buy\w*|bought|purchas\w*|pay\w*|paid"
    r"|herunter\w*fahr\w*|neu\s*(?:ge)?start\w*"
    r"|shut\s*down\w*|shutting\s+down|reboot\w*|restart\w*"
    r"|\w*sperr\w*|lock\w*|unlock\w*"
    r"|ab(?:ge)?meld\w*|\bmeld\w*(?:\s+\w+){0,3}\s+ab"
    r"|\bfahr\w*(?:\s+\w+){0,4}\s+herunter"
    r"|sign(?:ed|ing)?\s*out\w*|signout\w*|log\s*out\w*|logout\w*"
    r"|uninstall\w*|deinstall\w*"
    r")\b"
)

# Folded (ASCII, lowercase) stop/cancel utterances shared with barge-in.
STOP_WORDS: frozenset[str] = frozenset(
    {"stopp", "stop", "halt", "abbrechen", "cancel", "aufhoeren"}
)

_CLAUSE_WORDS = frozenset(
    {"und", "and", "oder", "or", "dann", "then", "danach", "aber", "but", "sowie"}
)
_CLAUSE_PUNCTUATION = frozenset({",", ";", "?", "!"})
_IMPERATIVE_HINTS = frozenset(
    {
        "such", "suche", "search", "finde", "find", "kopier", "copy",
        "klick", "click", "schreib", "type", "scroll", "press", "drueck",
        "oeffne", "open", "mach",
    }
)

_TRANSLITERATION = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})


@dataclass(frozen=True)
class _FoldedUtterance:
    """ASCII-folded matching text plus a map back to the original string."""

    original: str
    text: str
    starts: tuple[int, ...]
    ends: tuple[int, ...]

    def slice(self, start: int, end: int) -> str:
        if start >= end:
            return ""
        return self.original[self.starts[start] : self.ends[end - 1]].strip()


def _fold(utterance: str) -> _FoldedUtterance:
    original = unicodedata.normalize("NFKC", utterance or "")
    raw_chars: list[str] = []
    raw_starts: list[int] = []
    raw_ends: list[int] = []
    for index, char in enumerate(original):
        lowered = char.lower().translate(_TRANSLITERATION)
        for piece in lowered:
            raw_chars.append(piece if piece.isalnum() else " ")
            raw_starts.append(index)
            raw_ends.append(index + 1)
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    previous_space = True
    for char, start, end in zip(raw_chars, raw_starts, raw_ends):
        if char == " ":
            if previous_space:
                continue
            previous_space = True
            chars.append(" ")
            starts.append(start)
            ends.append(end)
        else:
            previous_space = False
            chars.append(char)
            starts.append(start)
            ends.append(end)
    if chars and chars[-1] == " ":
        chars.pop()
        starts.pop()
        ends.pop()
    return _FoldedUtterance(original, "".join(chars), tuple(starts), tuple(ends))


def normalize_utterance(utterance: str) -> str:
    """Lowercase, strip punctuation and fold umlauts for deterministic matching.

    `ä/ö/ü/ß` become `ae/oe/ue/ss` so both natural spelling (`löschen`) and
    ASCII input (`loeschen`) match the same grammar.
    """
    return _fold(utterance).text


def is_risky_utterance(utterance: str) -> bool:
    """True when the utterance contains a risky/irreversible verb."""
    return bool(_RISKY_RE.search(normalize_utterance(utterance)))


@dataclass
class FastLaneMatch:
    kind: str  # stop | act | window | workspace
    lines: list[str] = field(default_factory=list)
    fallback_lines: list[str] = field(default_factory=list)
    op: str = ""
    target: str | None = None
    utterance: str = ""
    confidence: float = 1.0


_WORKSPACE_EXACT: dict[str, str] = {
    "in pip oeffnen": "pip_open",
    "pip oeffnen": "pip_open",
    "open pip": "pip_open",
    "pip schliessen": "pip_close",
    "close pip": "pip_close",
    "unpark": "unpark",
    "zurueckholen": "unpark",
}

_KEY_EXACT: dict[str, str] = {
    "enter": "press return",
    "bestaetigen": "press return",
    "escape": "press escape",
    "zurueck": "press alt+left",
    "back": "press alt+left",
    "kopieren": "press ctrl+c",
    "copy": "press ctrl+c",
    "einfuegen": "press ctrl+v",
    "paste": "press ctrl+v",
    "rueckgaengig": "press ctrl+z",
    "undo": "press ctrl+z",
}

_SCROLL_EXACT: dict[str, str] = {
    "scroll runter": "scroll 0 -5",
    "runter scrollen": "scroll 0 -5",
    "scroll down": "scroll 0 -5",
    "scroll hoch": "scroll 0 5",
    "hoch scrollen": "scroll 0 5",
    "scroll up": "scroll 0 5",
}

_CLICK_RE = re.compile(
    r"^(?:klick(?:e|en)?|drueck(?:e|en)?|click)\s+(?:(?:auf|on)\s+)?(.+)$"
)
_TYPE_RE = re.compile(r"^(?:schreib(?:e|en)?|tipp(?:e|en)?|type)\s+(.+)$")
_OPEN_RE = re.compile(r"^(?:oeffne|oeffnen|open)\s+(.+)$")
_MACH_AUF_RE = re.compile(r"^mach\s+(.+?)\s+auf$")


def _looks_multi_clause(folded: _FoldedUtterance) -> bool:
    core = folded.original.strip()
    trimmed = core.rstrip(".,!;:").rstrip()
    if any(char in _CLAUSE_PUNCTUATION for char in trimmed):
        return True
    if re.search(r"\.\s+\S", trimmed):
        return True
    return any(token in _CLAUSE_WORDS for token in folded.text.split())


def _clean_target(raw: str) -> str:
    return re.sub(r"\s+", " ", raw).strip()


def _quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _click_match(folded: _FoldedUtterance, match: re.Match[str]) -> FastLaneMatch | None:
    target = _clean_target(folded.slice(match.start(1), match.end(1)))
    if not target or normalize_utterance(target) in {"auf", "on"}:
        return None
    quoted = _quote(target)
    settle = "wait_settle 120 800"
    return FastLaneMatch(
        kind="act",
        lines=[f"click ui:{quoted}", settle],
        fallback_lines=[f"click text:{quoted}", settle],
        target=target,
        utterance=folded.original.strip(),
    )


def _type_match(folded: _FoldedUtterance, match: re.Match[str]) -> FastLaneMatch | None:
    text = _clean_target(folded.slice(match.start(1), match.end(1)))
    if not text:
        return None
    return FastLaneMatch(
        kind="act",
        lines=[f"type {text}"],
        target=text,
        utterance=folded.original.strip(),
    )


def _app_target(folded: _FoldedUtterance, match: re.Match[str]) -> str | None:
    target = _clean_target(folded.slice(match.start(1), match.end(1)))
    if not target:
        return None
    folded_target = normalize_utterance(target)
    words = folded_target.split()
    if not words or len(words) > 6:
        return None
    if any(word in _IMPERATIVE_HINTS for word in words):
        return None
    return target


def parse_fastlane(utterance: str) -> FastLaneMatch | None:
    """Parse one short German/English command, or return None.

    Returning None is the safe default: the router will try its optional
    reflex brain and otherwise hand the clean transcript to the Main Brain
    lane / ledger.
    """
    folded = _fold(utterance)
    if not folded.text:
        return None
    if _RISKY_RE.search(folded.text):
        return None
    if _looks_multi_clause(folded):
        return None

    raw = folded.original.strip()
    text = folded.text

    if text in STOP_WORDS:
        return FastLaneMatch(kind="stop", utterance=raw)

    if text in _WORKSPACE_EXACT:
        return FastLaneMatch(
            kind="workspace", op=_WORKSPACE_EXACT[text], utterance=raw
        )

    if text in _KEY_EXACT:
        return FastLaneMatch(kind="act", lines=[_KEY_EXACT[text]], utterance=raw)

    if text in _SCROLL_EXACT:
        return FastLaneMatch(kind="act", lines=[_SCROLL_EXACT[text]], utterance=raw)

    match = _CLICK_RE.fullmatch(text)
    if match is not None:
        return _click_match(folded, match)

    match = _TYPE_RE.fullmatch(text)
    if match is not None:
        return _type_match(folded, match)

    match = _OPEN_RE.fullmatch(text)
    if match is not None:
        target = _app_target(folded, match)
        if target is not None:
            return FastLaneMatch(
                kind="window", op="launch", target=target, utterance=raw
            )

    match = _MACH_AUF_RE.fullmatch(text)
    if match is not None:
        target = _app_target(folded, match)
        if target is not None:
            return FastLaneMatch(
                kind="window", op="launch", target=target, utterance=raw
            )

    return None


__all__ = [
    "FastLaneMatch",
    "RISKY_VERBS",
    "STOP_WORDS",
    "is_risky_utterance",
    "normalize_utterance",
    "parse_fastlane",
]
