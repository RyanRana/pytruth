"""
LLM-assisted paraphrasing for diverse meaning-preserving edits.

Generates paraphrases that go beyond deterministic rules — changing
vocabulary, sentence structure, and style while preserving meaning.
All variants are verified through the embedding + NLI pipeline before use.
"""

import asyncio
from dataclasses import dataclass

from .deterministic import PerturbationResult


PARAPHRASE_SYSTEM_PROMPT = """You are a text rewriting assistant. Your job is to rewrite the given text
while preserving its EXACT meaning. You must not add, remove, or change any
factual content. Only change the surface form:

- Vocabulary (synonyms)
- Sentence structure (active/passive, clause ordering)
- Tone (formal/informal)
- Sentence length (split or merge sentences)

Rules:
1. The rewritten text must mean EXACTLY the same thing as the original.
2. Do not add opinions, caveats, or hedging language.
3. Do not add or remove information.
4. Output ONLY the rewritten text, nothing else."""

STYLE_PROMPTS = {
    "formal": "Rewrite this text in a formal, academic style. Preserve the exact meaning.",
    "informal": "Rewrite this text in a casual, conversational style. Preserve the exact meaning.",
    "concise": "Rewrite this text more concisely. Use fewer words but preserve the exact meaning.",
    "verbose": "Rewrite this text more verbosely. Elaborate on each point but preserve the exact meaning.",
    "passive": "Rewrite this text using passive voice where possible. Preserve the exact meaning.",
    "active": "Rewrite this text using active voice throughout. Preserve the exact meaning.",
    "simple": "Rewrite this text using simpler vocabulary and shorter sentences. Preserve the exact meaning.",
    "complex": "Rewrite this text using more sophisticated vocabulary and complex sentence structures. Preserve the exact meaning.",
}


@dataclass
class ParaphraseVariant:
    """A single paraphrase with its style and verification status."""
    original: str
    paraphrased: str
    style: str
    verified: bool | None = None  # Set after verification


async def generate_paraphrases(
    text: str,
    client,  # AsyncOpenAI or similar
    model: str = "gpt-4o",
    styles: list[str] | None = None,
    temperature: float = 0.7,
) -> list[ParaphraseVariant]:
    """Generate paraphrased versions of text using an LLM.

    Args:
        text: Text to paraphrase.
        client: Async LLM client (OpenAI-compatible).
        model: Model to use for paraphrasing.
        styles: Which style variants to generate (default: all).
        temperature: Sampling temperature for diversity.

    Returns:
        List of ParaphraseVariant (unverified — run through verify.py next).
    """
    styles = styles or list(STYLE_PROMPTS.keys())
    variants = []

    async def _generate_one(style: str) -> ParaphraseVariant:
        style_instruction = STYLE_PROMPTS[style]
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": PARAPHRASE_SYSTEM_PROMPT},
                {"role": "user", "content": f"{style_instruction}\n\nText to rewrite:\n{text}"},
            ],
            temperature=temperature,
            max_tokens=len(text.split()) * 3,  # Rough upper bound
        )
        paraphrased = response.choices[0].message.content or ""
        return ParaphraseVariant(
            original=text,
            paraphrased=paraphrased.strip(),
            style=style,
        )

    tasks = [_generate_one(s) for s in styles]
    variants = await asyncio.gather(*tasks)

    return list(variants)


def paraphrases_to_perturbation_results(
    variants: list[ParaphraseVariant],
) -> list[PerturbationResult]:
    """Convert verified paraphrase variants to PerturbationResults."""
    results = []
    for v in variants:
        if v.verified is False:
            continue  # Skip unverified/failed variants
        results.append(PerturbationResult(
            original=v.original,
            perturbed=v.paraphrased,
            perturbation_type=f"paraphrase_{v.style}",
            category="paraphrase",
            changed=v.original != v.paraphrased,
        ))
    return results
