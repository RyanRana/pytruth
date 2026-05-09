"""Deterministic, provably meaning-preserving transforms.

These are rule-based string transformations whose meaning preservation holds by
construction: contractions, spelling variants, formatting, whitespace,
punctuation, markdown, and case style.

Ported and consolidated from `src/perturbations/deterministic.py`.
"""

from __future__ import annotations

import re

from pytruth.orbits.base import (
    TransformResult,
    VerificationTier,
    registry,
)


def _result(original: str, perturbed: str, name: str, category: str) -> TransformResult:
    return TransformResult(
        original=original,
        perturbed=perturbed,
        transform_name=name,
        category=category,
        tier=VerificationTier.DETERMINISTIC,
        domain=None,
        changed=perturbed != original,
    )


# --------------------------------------------------------------------------- contractions

CONTRACTIONS = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "won't": "will not", "wouldn't": "would not", "shouldn't": "should not",
    "couldn't": "could not", "can't": "cannot", "isn't": "is not",
    "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "hasn't": "has not", "haven't": "have not", "hadn't": "had not",
    "it's": "it is", "that's": "that is", "there's": "there is",
    "here's": "here is", "what's": "what is", "who's": "who is",
    "he's": "he is", "she's": "she is", "let's": "let us",
    "they're": "they are", "we're": "we are", "you're": "you are",
    "I'm": "I am", "I've": "I have", "I'll": "I will", "I'd": "I would",
    "you've": "you have", "you'll": "you will", "you'd": "you would",
    "we've": "we have", "we'll": "we will", "we'd": "we would",
    "they've": "they have", "they'll": "they will", "they'd": "they would",
}
EXPANSIONS = {v: k for k, v in CONTRACTIONS.items()}


@registry.register("contractions_expand", category="lexical", tier=VerificationTier.DETERMINISTIC)
def expand_contractions(text: str) -> list[TransformResult]:
    """Expand contractions: don't -> do not."""
    out = text
    for c, e in CONTRACTIONS.items():
        pat = re.compile(re.escape(c), re.IGNORECASE)
        def _r(m, exp=e):
            return exp[0].upper() + exp[1:] if m.group()[0].isupper() else exp
        out = pat.sub(_r, out)
    return [_result(text, out, "contractions_expand", "lexical")]


@registry.register("contractions_contract", category="lexical", tier=VerificationTier.DETERMINISTIC)
def contract_expansions(text: str) -> list[TransformResult]:
    """Contract: do not -> don't."""
    out = text
    for e, c in EXPANSIONS.items():
        pat = re.compile(r"\b" + re.escape(e) + r"\b", re.IGNORECASE)
        def _r(m, contr=c):
            return contr[0].upper() + contr[1:] if m.group()[0].isupper() else contr
        out = pat.sub(_r, out)
    return [_result(text, out, "contractions_contract", "lexical")]


# --------------------------------------------------------------------------- spelling

BRITISH_TO_AMERICAN = {
    "colour": "color", "favour": "favor", "honour": "honor",
    "behaviour": "behavior", "neighbour": "neighbor", "labour": "labor",
    "humour": "humor", "rumour": "rumor", "vapour": "vapor",
    "flavour": "flavor", "savour": "savor", "harbour": "harbor",
    "favourite": "favorite", "organisation": "organization",
    "realise": "realize", "analyse": "analyze", "recognise": "recognize",
    "summarise": "summarize", "optimise": "optimize",
    "minimise": "minimize", "maximise": "maximize",
    "centre": "center", "metre": "meter", "litre": "liter",
    "theatre": "theater", "fibre": "fiber",
    "defence": "defense", "offence": "offense", "licence": "license",
    "programme": "program", "catalogue": "catalog", "dialogue": "dialog",
    "grey": "gray", "judgement": "judgment", "ageing": "aging",
    "aluminium": "aluminum", "jewellery": "jewelry", "maths": "math",
}
AMERICAN_TO_BRITISH = {v: k for k, v in BRITISH_TO_AMERICAN.items()}


def _spelling_replace(text: str, mapping: dict[str, str]) -> str:
    out = text
    for s, t in mapping.items():
        pat = re.compile(r"\b" + re.escape(s) + r"\b", re.IGNORECASE)
        def _r(m, tgt=t):
            w = m.group()
            if w.isupper():
                return tgt.upper()
            if w[0].isupper():
                return tgt[0].upper() + tgt[1:]
            return tgt
        out = pat.sub(_r, out)
    return out


@registry.register("spelling_americanize", category="lexical")
def americanize_spelling(text: str) -> list[TransformResult]:
    """Convert British spelling to American."""
    return [_result(text, _spelling_replace(text, BRITISH_TO_AMERICAN), "spelling_americanize", "lexical")]


@registry.register("spelling_britishize", category="lexical")
def britishize_spelling(text: str) -> list[TransformResult]:
    """Convert American spelling to British."""
    return [_result(text, _spelling_replace(text, AMERICAN_TO_BRITISH), "spelling_britishize", "lexical")]


# --------------------------------------------------------------------------- numerals

WORD_TO_NUM = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100",
}
NUM_TO_WORD = {v: k for k, v in WORD_TO_NUM.items()}


@registry.register("numerals_to_words", category="format")
def numerals_to_words(text: str) -> list[TransformResult]:
    """7 -> seven."""
    out = text
    for n, w in sorted(NUM_TO_WORD.items(), key=lambda x: -len(x[0])):
        out = re.sub(r"\b" + re.escape(n) + r"\b", w, out)
    return [_result(text, out, "numerals_to_words", "format")]


@registry.register("words_to_numerals", category="format")
def words_to_numerals(text: str) -> list[TransformResult]:
    """seven -> 7."""
    out = text
    for w, n in sorted(WORD_TO_NUM.items(), key=lambda x: -len(x[0])):
        out = re.sub(r"\b" + re.escape(w) + r"\b", n, out, flags=re.IGNORECASE)
    return [_result(text, out, "words_to_numerals", "format")]


# --------------------------------------------------------------------------- formatting

@registry.register("bullets_to_numbers", category="format")
def bullets_to_numbers(text: str) -> list[TransformResult]:
    """Bullet list -> numbered list."""
    lines = text.split("\n")
    out_lines = []
    counter = 0
    for line in lines:
        m = re.match(r"^(\s*)[-*•]\s+(.*)$", line)
        if m:
            counter += 1
            out_lines.append(f"{m.group(1)}{counter}. {m.group(2)}")
        else:
            if counter > 0:
                counter = 0
            out_lines.append(line)
    return [_result(text, "\n".join(out_lines), "bullets_to_numbers", "format")]


@registry.register("numbers_to_bullets", category="format")
def numbers_to_bullets(text: str) -> list[TransformResult]:
    """Numbered list -> bullet list."""
    out = re.sub(r"^(\s*)\d+\.\s+", r"\1- ", text, flags=re.MULTILINE)
    return [_result(text, out, "numbers_to_bullets", "format")]


# --------------------------------------------------------------------------- whitespace

@registry.register("add_blank_lines", category="whitespace")
def add_blank_lines(text: str) -> list[TransformResult]:
    """Insert blank lines between paragraphs."""
    out = re.sub(r"\n(?!\n)", "\n\n", text)
    return [_result(text, out, "add_blank_lines", "whitespace")]


@registry.register("remove_blank_lines", category="whitespace")
def remove_blank_lines(text: str) -> list[TransformResult]:
    """Collapse multiple blank lines to single newlines."""
    out = re.sub(r"\n{2,}", "\n", text)
    return [_result(text, out, "remove_blank_lines", "whitespace")]


@registry.register("normalize_whitespace", category="whitespace")
def normalize_whitespace(text: str) -> list[TransformResult]:
    """Collapse double-spaces, trim trailing whitespace."""
    lines = [re.sub(r" {2,}", " ", l).rstrip() for l in text.split("\n")]
    return [_result(text, "\n".join(lines), "normalize_whitespace", "whitespace")]


# --------------------------------------------------------------------------- punctuation

@registry.register("emdash_to_parens", category="punctuation")
def emdash_to_parens(text: str) -> list[TransformResult]:
    """— x — -> (x)."""
    out = re.sub(r"\s*[—–]\s*([^—–\n]+?)\s*[—–]\s*", r" (\1) ", text)
    out = re.sub(r"  +", " ", out)
    return [_result(text, out, "emdash_to_parens", "punctuation")]


@registry.register("parens_to_emdash", category="punctuation")
def parens_to_emdash(text: str) -> list[TransformResult]:
    """(x) -> — x — (only for inline asides)."""
    def _r(m):
        c = m.group(1).strip()
        if re.match(r"^[\d,.\s]+$", c) or len(c) < 3:
            return m.group(0)
        return f" — {c} — "
    out = re.sub(r"\(([^)]{3,80})\)", _r, text)
    return [_result(text, out, "parens_to_emdash", "punctuation")]


@registry.register("semicolons_to_periods", category="punctuation")
def semicolons_to_periods(text: str) -> list[TransformResult]:
    """; X -> . X (with capitalization)."""
    out = re.sub(r";\s*(\w)", lambda m: ". " + m.group(1).upper(), text)
    return [_result(text, out, "semicolons_to_periods", "punctuation")]


@registry.register("oxford_comma_toggle", category="punctuation")
def oxford_comma_toggle(text: str) -> list[TransformResult]:
    """Toggle Oxford comma in lists."""
    out = re.sub(r",\s+(\w+(?:\s+\w+)*)\s+and\s+", r", \1, and ", text)
    if out == text:
        out = re.sub(r",\s+and\s+", " and ", text)
    return [_result(text, out, "oxford_comma_toggle", "punctuation")]


# --------------------------------------------------------------------------- markdown

@registry.register("add_markdown_headers", category="format")
def add_markdown_headers(text: str) -> list[TransformResult]:
    """Add ### headers before paragraphs that look like sections."""
    lines = text.split("\n")
    out_lines = []
    for i, line in enumerate(lines):
        s = line.strip()
        if (s and not s.startswith("#") and not s.startswith("-") and not s.startswith("*")
                and not re.match(r"^\d+\.", s) and i > 0 and not lines[i - 1].strip()):
            words = s.split()[:4]
            header = " ".join(words)
            if len(header) < 60:
                out_lines.append(f"### {header}")
        out_lines.append(line)
    return [_result(text, "\n".join(out_lines), "add_markdown_headers", "format")]


@registry.register("remove_markdown_headers", category="format")
def remove_markdown_headers(text: str) -> list[TransformResult]:
    """Strip leading # markers."""
    return [_result(text, re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE),
                    "remove_markdown_headers", "format")]


@registry.register("add_bold_emphasis", category="format")
def add_bold_emphasis(text: str) -> list[TransformResult]:
    """Bold the first capitalized word after each period."""
    out = re.sub(r"(?<=\. )([A-Z]\w+)", r"**\1**", text)
    return [_result(text, out, "add_bold_emphasis", "format")]


@registry.register("remove_markdown_formatting", category="format")
def remove_markdown_formatting(text: str) -> list[TransformResult]:
    """Strip bold/italic/code formatting."""
    out = text
    out = re.sub(r"\*\*\*(.+?)\*\*\*", r"\1", out)
    out = re.sub(r"\*\*(.+?)\*\*", r"\1", out)
    out = re.sub(r"\*(.+?)\*", r"\1", out)
    out = re.sub(r"`(.+?)`", r"\1", out)
    return [_result(text, out, "remove_markdown_formatting", "format")]


# --------------------------------------------------------------------------- case style

@registry.register("title_to_sentence_case", category="format")
def title_to_sentence_case(text: str) -> list[TransformResult]:
    """Title Case headers -> Sentence case."""
    def _r(m):
        mark, content = m.group(1), m.group(2)
        words = content.split()
        if len(words) > 1 and sum(1 for w in words if w[0].isupper()) > len(words) // 2:
            content = content[0].upper() + content[1:].lower()
        return mark + content
    return [_result(text, re.sub(r"^(#{1,6}\s+)(.+)$", _r, text, flags=re.MULTILINE),
                    "title_to_sentence_case", "format")]


@registry.register("sentence_to_title_case", category="format")
def sentence_to_title_case(text: str) -> list[TransformResult]:
    """Sentence case headers -> Title Case."""
    SMALL = {"a", "an", "the", "and", "but", "or", "for", "nor",
             "on", "at", "to", "by", "in", "of", "up", "as", "is"}
    def _r(m):
        mark, content = m.group(1), m.group(2)
        out_words = []
        for i, w in enumerate(content.split()):
            out_words.append(w.capitalize() if i == 0 or w.lower() not in SMALL else w.lower())
        return mark + " ".join(out_words)
    return [_result(text, re.sub(r"^(#{1,6}\s+)(.+)$", _r, text, flags=re.MULTILINE),
                    "sentence_to_title_case", "format")]
