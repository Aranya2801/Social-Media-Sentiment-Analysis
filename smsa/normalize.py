"""Tweet normalisation, one switch per step so each can be ablated.

Steps, in the order they run:

  repair     decode literal \\uXXXX escapes and HTML entities, straighten
             curly quotes. The TweetEval sentiment train/val files were
             written as ASCII with escapes ("can\\u2019t", "red\\u002c"),
             the test file as real Unicode.
  emoji      keep | drop | words   ("😩" -> " weary face ")
  hashtag    keep | strip | segment ("#HappyBirthdayRemusLupin" -> "happy birthday remus lupin")
  elongation "soooo goooood" -> "soo good"
  lowercase
"""

from __future__ import annotations

import html
import re
from dataclasses import asdict, dataclass, replace

import emoji as emoji_lib
from nltk.tokenize import TweetTokenizer
from wordsegment import load as _ws_load
from wordsegment import segment as _ws_segment

_ESC_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2026": "..."})
_HASHTAG_RE = re.compile(r"#(\w+)")
_ELONG_RE = re.compile(r"(\w)\1{2,}")
_CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])")

_tok = TweetTokenizer(preserve_case=True, reduce_len=False, strip_handles=False)
_ws_loaded = False
_seg_cache: dict[str, str] = {}


@dataclass(frozen=True)
class Config:
    repair: bool = True
    emoji: str = "words"  # keep | drop | words
    hashtag: str = "segment"  # keep | strip | segment
    elongation: bool = True
    lowercase: bool = True

    def changed(self, **kw) -> "Config":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        return asdict(self)


FULL = Config()
RAW = Config(repair=False, emoji="keep", hashtag="keep", elongation=False, lowercase=False)

# Leave-one-out ablations from FULL, plus the two "other" settings for emoji and hashtags.
ABLATIONS: dict[str, Config] = {
    "full": FULL,
    "no_repair": FULL.changed(repair=False),
    "emoji_keep": FULL.changed(emoji="keep"),
    "emoji_drop": FULL.changed(emoji="drop"),
    "hashtag_keep": FULL.changed(hashtag="keep"),
    "hashtag_strip": FULL.changed(hashtag="strip"),
    "no_elongation": FULL.changed(elongation=False),
    "no_lowercase": FULL.changed(lowercase=False),
    "raw": RAW,
}


def repair(text: str) -> str:
    text = _ESC_RE.sub(lambda m: chr(int(m.group(1), 16)), text)
    text = html.unescape(text)
    return text.translate(_QUOTES)


def segment_hashtag(tag: str) -> str:
    """Split a hashtag body into words. CamelCase is trusted when present,
    otherwise fall back to the unigram segmenter (Norvig's wordsegment)."""
    global _ws_loaded
    if tag in _seg_cache:
        return _seg_cache[tag]
    parts = [p for p in _CAMEL_RE.split(tag) if p]
    if len(parts) == 1:
        if not _ws_loaded:
            _ws_load()
            _ws_loaded = True
        words = _ws_segment(tag) or [tag.lower()]
        # the segmenter lowercases; put the case back if the tag was all caps
        out = " ".join(w.upper() if tag.isupper() else w for w in words)
    else:
        out = " ".join(parts)
    _seg_cache[tag] = out
    return out


def _emoji_words(text: str) -> str:
    def name(e: str, _data: dict) -> str:
        return " " + emoji_lib.demojize(e, delimiters=("", "")).replace("_", " ") + " "

    return emoji_lib.replace_emoji(text, replace=name)


def normalize(text: str, cfg: Config = FULL) -> str:
    if cfg.repair:
        text = repair(text)
    if cfg.emoji == "drop":
        text = emoji_lib.replace_emoji(text, replace=" ")
    elif cfg.emoji == "words":
        text = _emoji_words(text)
    if cfg.hashtag == "strip":
        text = _HASHTAG_RE.sub(r"\1", text)
    elif cfg.hashtag == "segment":
        text = _HASHTAG_RE.sub(lambda m: segment_hashtag(m.group(1)), text)
    if cfg.elongation:
        text = _ELONG_RE.sub(r"\1\1", text)
    if cfg.lowercase:
        text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return _tok.tokenize(text)


def has_emoji(text: str) -> bool:
    return emoji_lib.emoji_count(text) > 0


def emojis(text: str) -> list[str]:
    return [m["emoji"] for m in emoji_lib.emoji_list(text)]
