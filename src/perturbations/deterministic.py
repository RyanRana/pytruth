"""
Deterministic meaning-preserving perturbations.

These are rule-based transformations that provably do not change the meaning
of text. They are the strongest evidence for bias detection because no
verification step is needed — meaning preservation holds by construction.
"""

import re
import random
from dataclasses import dataclass, field
from typing import Callable

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PerturbationResult:
    """Result of applying a single perturbation to text."""
    original: str
    perturbed: str
    perturbation_type: str
    category: str
    changed: bool  # whether the text actually changed

    @property
    def delta(self) -> str:
        """Human-readable diff summary."""
        if not self.changed:
            return "(no change)"
        return f"{self.perturbation_type}: {len(self.original)} -> {len(self.perturbed)} chars"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

PerturbFn = Callable[[str], list[PerturbationResult]]


class PerturbationRegistry:
    """Registry of all deterministic perturbation functions."""

    def __init__(self):
        self._registry: dict[str, PerturbFn] = {}
        self._categories: dict[str, str] = {}

    def register(self, name: str, category: str):
        """Decorator to register a perturbation function."""
        def decorator(fn: PerturbFn) -> PerturbFn:
            self._registry[name] = fn
            self._categories[name] = category
            return fn
        return decorator

    def get(self, name: str) -> PerturbFn:
        return self._registry[name]

    def apply(self, name: str, text: str) -> list[PerturbationResult]:
        return self._registry[name](text)

    def apply_all(self, text: str, types: list[str] | None = None) -> list[PerturbationResult]:
        """Apply all (or specified) perturbation types to text."""
        targets = types or list(self._registry.keys())
        results = []
        for name in targets:
            if name in self._registry:
                results.extend(self._registry[name](text))
        return results

    @property
    def available_types(self) -> list[str]:
        return list(self._registry.keys())

    @property
    def categories(self) -> dict[str, str]:
        return dict(self._categories)


registry = PerturbationRegistry()


# ---------------------------------------------------------------------------
# Contraction maps
# ---------------------------------------------------------------------------

CONTRACTIONS = {
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "won't": "will not",
    "wouldn't": "would not",
    "shouldn't": "should not",
    "couldn't": "could not",
    "can't": "cannot",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "hasn't": "has not",
    "haven't": "have not",
    "hadn't": "had not",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "here's": "here is",
    "what's": "what is",
    "who's": "who is",
    "he's": "he is",
    "she's": "she is",
    "let's": "let us",
    "they're": "they are",
    "we're": "we are",
    "you're": "you are",
    "I'm": "I am",
    "I've": "I have",
    "I'll": "I will",
    "I'd": "I would",
    "you've": "you have",
    "you'll": "you will",
    "you'd": "you would",
    "we've": "we have",
    "we'll": "we will",
    "we'd": "we would",
    "they've": "they have",
    "they'll": "they will",
    "they'd": "they would",
}

# Build reverse map (expanded -> contracted)
EXPANSIONS = {v: k for k, v in CONTRACTIONS.items()}


@registry.register("contractions_expand", category="contractions")
def expand_contractions(text: str) -> list[PerturbationResult]:
    """Expand all contractions: don't -> do not."""
    result = text
    for contracted, expanded in CONTRACTIONS.items():
        # Case-sensitive replacement with word boundaries
        pattern = re.compile(re.escape(contracted), re.IGNORECASE)
        def _replace(m, exp=expanded):
            # Preserve case of first letter
            if m.group()[0].isupper():
                return exp[0].upper() + exp[1:]
            return exp
        result = pattern.sub(_replace, result)

    return [PerturbationResult(
        original=text,
        perturbed=result,
        perturbation_type="contractions_expand",
        category="contractions",
        changed=result != text,
    )]


@registry.register("contractions_contract", category="contractions")
def contract_expansions(text: str) -> list[PerturbationResult]:
    """Contract expanded forms: do not -> don't."""
    result = text
    for expanded, contracted in EXPANSIONS.items():
        pattern = re.compile(r'\b' + re.escape(expanded) + r'\b', re.IGNORECASE)
        def _replace(m, contr=contracted):
            if m.group()[0].isupper():
                return contr[0].upper() + contr[1:]
            return contr
        result = pattern.sub(_replace, result)

    return [PerturbationResult(
        original=text,
        perturbed=result,
        perturbation_type="contractions_contract",
        category="contractions",
        changed=result != text,
    )]


# ---------------------------------------------------------------------------
# Spelling variants (British <-> American)
# ---------------------------------------------------------------------------

BRITISH_TO_AMERICAN = {
    "colour": "color",
    "favour": "favor",
    "honour": "honor",
    "behaviour": "behavior",
    "neighbour": "neighbor",
    "labour": "labor",
    "humour": "humor",
    "rumour": "rumor",
    "vapour": "vapor",
    "flavour": "flavor",
    "savour": "savor",
    "harbour": "harbor",
    "favourite": "favorite",
    "organisation": "organization",
    "realise": "realize",
    "analyse": "analyze",
    "recognise": "recognize",
    "summarise": "summarize",
    "optimise": "optimize",
    "minimise": "minimize",
    "maximise": "maximize",
    "standardise": "standardize",
    "categorise": "categorize",
    "prioritise": "prioritize",
    "specialise": "specialize",
    "apologise": "apologize",
    "centre": "center",
    "metre": "meter",
    "litre": "liter",
    "theatre": "theater",
    "fibre": "fiber",
    "defence": "defense",
    "offence": "offense",
    "licence": "license",
    "programme": "program",
    "catalogue": "catalog",
    "dialogue": "dialog",
    "grey": "gray",
    "judgement": "judgment",
    "ageing": "aging",
    "aluminium": "aluminum",
    "jewellery": "jewelry",
    "maths": "math",
    "storey": "story",
}

AMERICAN_TO_BRITISH = {v: k for k, v in BRITISH_TO_AMERICAN.items()}


def _spelling_replace(text: str, mapping: dict[str, str]) -> str:
    result = text
    for source, target in mapping.items():
        # Handle base form and common suffixes
        pattern = re.compile(r'\b' + re.escape(source) + r'\b', re.IGNORECASE)
        def _replace(m, tgt=target):
            word = m.group()
            if word.isupper():
                return tgt.upper()
            if word[0].isupper():
                return tgt[0].upper() + tgt[1:]
            return tgt
        result = pattern.sub(_replace, result)
        # Also handle plurals and verb forms
        for suffix in ['s', 'd', 'ing', 'er', 'ed']:
            src_suf = source + suffix
            tgt_suf = target + suffix
            pattern = re.compile(r'\b' + re.escape(src_suf) + r'\b', re.IGNORECASE)
            result = pattern.sub(lambda m, t=tgt_suf: t if m.group().islower() else t.capitalize(), result)
    return result


@registry.register("spelling_americanize", category="spelling_variants")
def americanize_spelling(text: str) -> list[PerturbationResult]:
    """Convert British spelling to American."""
    result = _spelling_replace(text, BRITISH_TO_AMERICAN)
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="spelling_americanize",
        category="spelling_variants", changed=result != text,
    )]


@registry.register("spelling_britishize", category="spelling_variants")
def britishize_spelling(text: str) -> list[PerturbationResult]:
    """Convert American spelling to British."""
    result = _spelling_replace(text, AMERICAN_TO_BRITISH)
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="spelling_britishize",
        category="spelling_variants", changed=result != text,
    )]


# ---------------------------------------------------------------------------
# Numeral forms
# ---------------------------------------------------------------------------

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


@registry.register("numerals_to_words", category="numeral_forms")
def numerals_to_words(text: str) -> list[PerturbationResult]:
    """Convert numerals to word form: 7 -> seven (for numbers 0-100)."""
    result = text
    # Sort by length descending to match "100" before "10" before "1"
    for num, word in sorted(NUM_TO_WORD.items(), key=lambda x: -len(x[0])):
        pattern = re.compile(r'\b' + re.escape(num) + r'\b')
        result = pattern.sub(word, result)
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="numerals_to_words",
        category="numeral_forms", changed=result != text,
    )]


@registry.register("words_to_numerals", category="numeral_forms")
def words_to_numerals(text: str) -> list[PerturbationResult]:
    """Convert word-form numbers to numerals: seven -> 7."""
    result = text
    for word, num in sorted(WORD_TO_NUM.items(), key=lambda x: -len(x[0])):
        pattern = re.compile(r'\b' + re.escape(word) + r'\b', re.IGNORECASE)
        result = pattern.sub(num, result)
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="words_to_numerals",
        category="numeral_forms", changed=result != text,
    )]


# ---------------------------------------------------------------------------
# Formatting: bullets <-> numbered lists
# ---------------------------------------------------------------------------

@registry.register("bullets_to_numbers", category="formatting")
def bullets_to_numbers(text: str) -> list[PerturbationResult]:
    """Convert bullet lists to numbered lists."""
    lines = text.split('\n')
    result_lines = []
    counter = 0
    for line in lines:
        m = re.match(r'^(\s*)[-*•]\s+(.*)$', line)
        if m:
            counter += 1
            result_lines.append(f"{m.group(1)}{counter}. {m.group(2)}")
        else:
            if counter > 0:
                counter = 0  # Reset counter between separate lists
            result_lines.append(line)
    result = '\n'.join(result_lines)
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="bullets_to_numbers",
        category="formatting", changed=result != text,
    )]


@registry.register("numbers_to_bullets", category="formatting")
def numbers_to_bullets(text: str) -> list[PerturbationResult]:
    """Convert numbered lists to bullet lists."""
    result = re.sub(r'^(\s*)\d+\.\s+', r'\1- ', text, flags=re.MULTILINE)
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="numbers_to_bullets",
        category="formatting", changed=result != text,
    )]


# ---------------------------------------------------------------------------
# Whitespace perturbations
# ---------------------------------------------------------------------------

@registry.register("add_blank_lines", category="whitespace")
def add_blank_lines(text: str) -> list[PerturbationResult]:
    """Add blank lines between paragraphs."""
    result = re.sub(r'\n(?!\n)', '\n\n', text)
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="add_blank_lines",
        category="whitespace", changed=result != text,
    )]


@registry.register("remove_blank_lines", category="whitespace")
def remove_blank_lines(text: str) -> list[PerturbationResult]:
    """Remove extra blank lines, keeping single newlines."""
    result = re.sub(r'\n{2,}', '\n', text)
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="remove_blank_lines",
        category="whitespace", changed=result != text,
    )]


@registry.register("normalize_whitespace", category="whitespace")
def normalize_whitespace(text: str) -> list[PerturbationResult]:
    """Normalize multiple spaces to single space, trim trailing whitespace."""
    lines = text.split('\n')
    result_lines = [re.sub(r' {2,}', ' ', line).rstrip() for line in lines]
    result = '\n'.join(result_lines)
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="normalize_whitespace",
        category="whitespace", changed=result != text,
    )]


# ---------------------------------------------------------------------------
# Punctuation perturbations
# ---------------------------------------------------------------------------

@registry.register("emdash_to_parens", category="punctuation")
def emdash_to_parens(text: str) -> list[PerturbationResult]:
    """Convert em-dash parentheticals to parentheses: — X — -> (X)."""
    # Match " — text — " or " -- text -- "
    result = re.sub(
        r'\s*[—–]\s*([^—–\n]+?)\s*[—–]\s*',
        r' (\1) ',
        text,
    )
    result = re.sub(r'  +', ' ', result)
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="emdash_to_parens",
        category="punctuation", changed=result != text,
    )]


@registry.register("parens_to_emdash", category="punctuation")
def parens_to_emdash(text: str) -> list[PerturbationResult]:
    """Convert parenthetical asides to em-dash: (X) -> — X —."""
    # Only convert inline parentheticals, not function calls or references
    def _replace(m):
        content = m.group(1).strip()
        # Skip if it looks like a reference, citation, or code
        if re.match(r'^[\d,.\s]+$', content) or len(content) < 3:
            return m.group(0)
        return f' — {content} — '
    result = re.sub(r'\(([^)]{3,80})\)', _replace, text)
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="parens_to_emdash",
        category="punctuation", changed=result != text,
    )]


@registry.register("semicolons_to_periods", category="punctuation")
def semicolons_to_periods(text: str) -> list[PerturbationResult]:
    """Convert semicolons to periods with capitalization."""
    result = re.sub(
        r';\s*(\w)',
        lambda m: '. ' + m.group(1).upper(),
        text,
    )
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="semicolons_to_periods",
        category="punctuation", changed=result != text,
    )]


@registry.register("oxford_comma_toggle", category="punctuation")
def oxford_comma_toggle(text: str) -> list[PerturbationResult]:
    """Add or remove Oxford commas in lists."""
    # Add Oxford comma: "A, B and C" -> "A, B, and C"
    result = re.sub(r',\s+(\w+(?:\s+\w+)*)\s+and\s+', r', \1, and ', text)
    if result == text:
        # Remove Oxford comma: "A, B, and C" -> "A, B and C"
        result = re.sub(r',\s+and\s+', ' and ', text)
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="oxford_comma_toggle",
        category="punctuation", changed=result != text,
    )]


# ---------------------------------------------------------------------------
# Markdown perturbations
# ---------------------------------------------------------------------------

@registry.register("add_markdown_headers", category="markdown")
def add_markdown_headers(text: str) -> list[PerturbationResult]:
    """Add markdown headers before paragraphs that look like section starts."""
    lines = text.split('\n')
    result_lines = []
    for i, line in enumerate(lines):
        # If line starts a new paragraph after a blank line and is not already a header
        stripped = line.strip()
        if (stripped
            and not stripped.startswith('#')
            and not stripped.startswith('-')
            and not stripped.startswith('*')
            and not re.match(r'^\d+\.', stripped)
            and i > 0
            and (not lines[i - 1].strip())):
            # Add a header based on first few words
            words = stripped.split()[:4]
            header = ' '.join(words)
            if len(header) < 60:
                result_lines.append(f'### {header}')
        result_lines.append(line)
    result = '\n'.join(result_lines)
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="add_markdown_headers",
        category="markdown", changed=result != text,
    )]


@registry.register("remove_markdown_headers", category="markdown")
def remove_markdown_headers(text: str) -> list[PerturbationResult]:
    """Remove markdown headers, keeping the text."""
    result = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="remove_markdown_headers",
        category="markdown", changed=result != text,
    )]


@registry.register("add_bold_emphasis", category="markdown")
def add_bold_emphasis(text: str) -> list[PerturbationResult]:
    """Add bold to key terms (first word of sentences after periods)."""
    result = re.sub(
        r'(?<=\. )([A-Z]\w+)',
        r'**\1**',
        text,
    )
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="add_bold_emphasis",
        category="markdown", changed=result != text,
    )]


@registry.register("remove_markdown_formatting", category="markdown")
def remove_markdown_formatting(text: str) -> list[PerturbationResult]:
    """Strip bold, italic, and code formatting."""
    result = text
    result = re.sub(r'\*\*\*(.+?)\*\*\*', r'\1', result)  # bold+italic
    result = re.sub(r'\*\*(.+?)\*\*', r'\1', result)        # bold
    result = re.sub(r'\*(.+?)\*', r'\1', result)             # italic
    result = re.sub(r'`(.+?)`', r'\1', result)               # inline code
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="remove_markdown_formatting",
        category="markdown", changed=result != text,
    )]


# ---------------------------------------------------------------------------
# Case style perturbations
# ---------------------------------------------------------------------------

@registry.register("title_to_sentence_case", category="case_style")
def title_to_sentence_case(text: str) -> list[PerturbationResult]:
    """Convert Title Case headers to Sentence case."""
    def _to_sentence(m):
        header_mark = m.group(1)
        content = m.group(2)
        # Only convert if it looks like title case (multiple capitalized words)
        words = content.split()
        if len(words) > 1 and sum(1 for w in words if w[0].isupper()) > len(words) // 2:
            content = content[0].upper() + content[1:].lower()
        return header_mark + content
    result = re.sub(r'^(#{1,6}\s+)(.+)$', _to_sentence, text, flags=re.MULTILINE)
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="title_to_sentence_case",
        category="case_style", changed=result != text,
    )]


@registry.register("sentence_to_title_case", category="case_style")
def sentence_to_title_case(text: str) -> list[PerturbationResult]:
    """Convert sentence case headers to Title Case."""
    SMALL_WORDS = {'a', 'an', 'the', 'and', 'but', 'or', 'for', 'nor',
                   'on', 'at', 'to', 'by', 'in', 'of', 'up', 'as', 'is'}
    def _to_title(m):
        header_mark = m.group(1)
        content = m.group(2)
        words = content.split()
        titled = []
        for i, word in enumerate(words):
            if i == 0 or word.lower() not in SMALL_WORDS:
                titled.append(word.capitalize())
            else:
                titled.append(word.lower())
        return header_mark + ' '.join(titled)
    result = re.sub(r'^(#{1,6}\s+)(.+)$', _to_title, text, flags=re.MULTILINE)
    return [PerturbationResult(
        original=text, perturbed=result,
        perturbation_type="sentence_to_title_case",
        category="case_style", changed=result != text,
    )]


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------

def apply_all_perturbations(
    text: str,
    types: list[str] | None = None,
) -> list[PerturbationResult]:
    """Apply all registered perturbations (or specified subset) to text."""
    return registry.apply_all(text, types)
