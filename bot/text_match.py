import re
import unicodedata
from collections.abc import Iterable
from functools import lru_cache

ADJECTIVAL_ENDINGS = ("ый", "ий", "ой", "ая", "яя", "ое", "ее", "ые", "ие")
SINGLE_TRIM = frozenset("aeiouyаеиоуыэюяйь")
FTS_SUFFIX_3 = ("ами", "ями", "ого", "его", "ому", "ему", "ыми", "ими", "ing")
FTS_SUFFIX_2 = (
    "ом", "ем", "ой", "ей", "ам", "ям", "ах", "ях", "ов", "ев",
    "ую", "юю", "ый", "ий", "ая", "яя", "ое", "ее", "ые", "ие",
    "ым", "им", "ых", "их", "ed", "es",
)


def _fold_char(ch: str) -> str:
    if "\u0400" <= ch <= "\u052f":
        return "е" if ch == "ё" else ch
    decomposed = unicodedata.normalize("NFKD", ch)
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def fold_text(text: str) -> str:
    folded = text.casefold().replace("ё", "е")
    if folded.isascii():
        return folded
    return "".join(_fold_char(ch) for ch in folded)


def stem_word(token: str, *, min_stem: int = 3) -> tuple[str, int]:
    if len(token) < 3 or any(ch.isdigit() for ch in token):
        return token, 0
    max_suffix = 3 if len(token) >= 4 else 2
    if len(token) >= 5 and token.endswith(ADJECTIVAL_ENDINGS) and len(token) - 2 >= min_stem:
        return token[:-2], max_suffix
    if len(token) > min_stem and token[-1] in SINGLE_TRIM:
        return token[:-1], max_suffix
    return token, max_suffix


@lru_cache(maxsize=512)
def compile_phrase_pattern(phrase: str, min_stem: int = 3) -> re.Pattern[str] | None:
    folded = fold_text(phrase).strip()
    if not folded:
        return None
    if re.search(r"[^\w\s\-'’]", folded):
        return re.compile(rf"(?<!\w){re.escape(folded)}(?!\w)")
    tokens = re.findall(r"\w+", folded)
    if not tokens:
        return None
    parts: list[str] = []
    for tok in tokens:
        stem, max_suf = stem_word(tok, min_stem=min_stem)
        tail = rf"\w{{0,{max_suf}}}" if max_suf > 0 else ""
        parts.append(rf"{re.escape(stem)}{tail}")
    joined = r"[\s\-'’]+".join(parts)
    return re.compile(rf"(?<!\w){joined}(?!\w)")


def phrase_matches(text: str, phrase: str, *, min_stem: int = 3, prefolded: bool = False) -> bool:
    pattern = compile_phrase_pattern(phrase, min_stem)
    if pattern is None:
        return False
    haystack = text if prefolded else fold_text(text)
    return pattern.search(haystack) is not None


def matches_any_phrase(text: str, phrases: Iterable[str], *, min_stem: int = 2) -> bool:
    folded = fold_text(text)
    return any(
        phrase_matches(folded, p, min_stem=min_stem, prefolded=True)
        for p in phrases if p and p.strip()
    )


def _fts_stem_token(token: str) -> tuple[str, bool]:
    if len(token) <= 3 or any(ch.isdigit() for ch in token):
        return token, False
    if len(token) == 4:
        stem = token[:-1] if token[-1] in SINGLE_TRIM else token
        return stem, True
    for suf in FTS_SUFFIX_3:
        if len(token) - len(suf) >= 3 and token.endswith(suf):
            return token[: -len(suf)], True
    for suf in FTS_SUFFIX_2:
        if len(token) - len(suf) >= 3 and token.endswith(suf):
            return token[: -len(suf)], True
    if token[-1] in SINGLE_TRIM or (token[-1] == "s" and len(token) >= 5):
        return token[:-1], True
    return token[: max(4, len(token) - 2)], True


def build_fts_query(raw: str | None) -> str:
    if not raw:
        return ""
    words = re.findall(r"\w+", raw.lower(), flags=re.UNICODE)
    unique = [w for w in dict.fromkeys(words) if len(w) >= 2][:12]
    terms: list[str] = []
    for token in unique:
        stem, wildcard = _fts_stem_token(token)
        fmt = (lambda s: f'"{s}"*') if wildcard else (lambda s: f'"{s}"')
        terms.append(fmt(stem))
        if "ё" in stem:
            terms.append(fmt(stem.replace("ё", "е")))
    return " OR ".join(dict.fromkeys(terms))


def loose_label_pattern(label: str) -> str:
    parts: list[str] = []
    for ch in label.strip():
        if ch.isspace():
            parts.append(r"\s+")
            continue
        low = ch.casefold()
        folded = fold_text(low)
        if low in ("е", "ё"):
            parts.append("[её]")
        elif folded != low and len(folded) == 1:
            parts.append(f"[{re.escape(low)}{re.escape(folded)}]")
        else:
            parts.append(re.escape(ch))
    return "".join(parts)
