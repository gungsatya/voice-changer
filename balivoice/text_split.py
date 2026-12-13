"""Split Balinese speech text into sentences short enough for one TTS call."""

import re

_SENT_END = re.compile(r"(?<=[.!?])\s+")


def _pack(pieces: list[str], sep: str, max_chars: int) -> list[str]:
    out: list[str] = []
    cur = ""
    for p in pieces:
        cand = f"{cur}{sep}{p}" if cur else p
        if len(cand) <= max_chars:
            cur = cand
        else:
            if cur:
                out.append(cur)
            cur = p
    if cur:
        out.append(cur)
    return out


def _shorten(sentence: str, max_chars: int) -> list[str]:
    if len(sentence) <= max_chars:
        return [sentence]
    commas = [c.strip() for c in re.split(r"(?<=,)\s*", sentence) if c.strip()]
    out: list[str] = []
    for chunk in _pack(commas, " ", max_chars):
        out.extend([chunk] if len(chunk) <= max_chars else _pack(chunk.split(), " ", max_chars))
    return out


_SPEAKABLE = re.compile(r"\w")


def split_sentences(text: str, max_chars: int = 200) -> list[str]:
    out: list[str] = []
    for line in (text or "").splitlines():
        for sent in _SENT_END.split(line.strip()):
            sent = " ".join(sent.split())
            if not sent:
                continue
            if not _SPEAKABLE.search(sent):  # "…", "—", quotes: nothing to say, keep with previous
                if out:
                    out[-1] = f"{out[-1]} {sent}"
                continue
            out.extend(_shorten(sent, max_chars))
    return out
