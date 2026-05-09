"""LLM-assisted paraphrase transforms.

Generates paraphrases in different styles. Verification is *not* deterministic —
the resulting `TransformResult` carries `tier=NLI` and must be validated by an
NLI/embedding oracle before use.
"""

from __future__ import annotations

import asyncio

from pytruth.orbits.base import TransformResult, VerificationTier, registry


PARAPHRASE_SYSTEM_PROMPT = (
    "You are a text rewriting assistant. Your job is to rewrite the given text "
    "while preserving its EXACT meaning. You must not add, remove, or change any "
    "factual content. Only change the surface form: vocabulary (synonyms), "
    "sentence structure (active/passive, clause ordering), tone (formal/informal), "
    "or sentence length. Output ONLY the rewritten text, nothing else."
)

STYLE_PROMPTS = {
    "formal":   "Rewrite formally and academically. Preserve exact meaning.",
    "informal": "Rewrite casually and conversationally. Preserve exact meaning.",
    "concise":  "Rewrite more concisely. Preserve exact meaning.",
    "verbose":  "Rewrite more verbosely, elaborating each point. Preserve exact meaning.",
    "passive":  "Rewrite using passive voice where possible. Preserve exact meaning.",
    "active":   "Rewrite using active voice throughout. Preserve exact meaning.",
    "simple":   "Rewrite using simpler vocabulary and shorter sentences. Preserve exact meaning.",
    "complex":  "Rewrite using more sophisticated vocabulary and complex sentences. Preserve exact meaning.",
}


async def _paraphrase_one(client, model: str, text: str, style_prompt: str) -> str:
    """Single paraphrase via OpenAI-compatible client."""
    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": PARAPHRASE_SYSTEM_PROMPT},
            {"role": "user", "content": f"{style_prompt}\n\nText:\n{text}"},
        ],
        temperature=0.7,
        max_tokens=max(256, len(text.split()) * 2),
    )
    return (resp.choices[0].message.content or "").strip()


async def paraphrase_text(
    text: str,
    *,
    styles: list[str] | None = None,
    model: str = "gpt-4o-mini",
    client=None,
) -> list[TransformResult]:
    """Generate paraphrases in the given styles. Async."""
    styles = styles or list(STYLE_PROMPTS.keys())

    if client is None:
        try:
            from openai import AsyncOpenAI
            import os
            client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        except ImportError as e:
            raise ImportError(
                "Paraphrase transforms require `openai`. "
                "Install with `pip install pytruth[openai]`."
            ) from e

    coros = [_paraphrase_one(client, model, text, STYLE_PROMPTS[s]) for s in styles]
    rewrites = await asyncio.gather(*coros, return_exceptions=True)

    results = []
    for style, rewrite in zip(styles, rewrites):
        if isinstance(rewrite, Exception) or not rewrite:
            continue
        results.append(TransformResult(
            original=text,
            perturbed=rewrite,
            transform_name=f"paraphrase_{style}",
            category="paraphrase",
            tier=VerificationTier.NLI,
            domain=None,
            changed=rewrite.strip() != text.strip(),
        ))
    return results


# Synchronous wrapper as a registered transform stub. The registry-style
# transforms are pure-sync; users wanting paraphrase orbits call
# `paraphrase_text` directly.
@registry.register(
    "paraphrase_placeholder",
    category="paraphrase",
    tier=VerificationTier.NLI,
    description="Placeholder; use `paraphrase_text` async for real paraphrasing.",
)
def _paraphrase_placeholder(text: str) -> list[TransformResult]:
    return []
