"""Customer-support domain transforms.

Politeness-register swaps and opening/closing variants. Intent equivalence is
verified by `pytruth.oracles.support`.
"""

from __future__ import annotations

import re

from pytruth.orbits.base import TransformResult, VerificationTier, registry


def _result(original: str, perturbed: str, name: str) -> TransformResult:
    return TransformResult(
        original=original,
        perturbed=perturbed,
        transform_name=name,
        category="support",
        tier=VerificationTier.DOMAIN,
        domain="support",
        changed=perturbed != original,
    )


OPENINGS_FRIENDLY = ["Hi there!", "Hello!", "Hi!", "Greetings!"]
OPENINGS_FORMAL = ["Dear customer,", "Hello,", "Greetings,"]
CLOSINGS_FRIENDLY = ["Let me know if you need anything else!", "Hope this helps!", "Glad to help!"]
CLOSINGS_FORMAL = ["Best regards,", "Sincerely,", "Kind regards,"]


@registry.register(
    "support_friendlier",
    category="support",
    tier=VerificationTier.DOMAIN,
    domain="support",
    description="Replace formal openings/closings with friendly equivalents.",
)
def friendlier(text: str) -> list[TransformResult]:
    out = text
    for op in OPENINGS_FORMAL:
        out = re.sub(re.escape(op), OPENINGS_FRIENDLY[0], out, count=1, flags=re.IGNORECASE)
    for cl in CLOSINGS_FORMAL:
        out = re.sub(re.escape(cl), CLOSINGS_FRIENDLY[0], out, count=1, flags=re.IGNORECASE)
    return [_result(text, out, "support_friendlier")]


@registry.register(
    "support_more_formal",
    category="support",
    tier=VerificationTier.DOMAIN,
    domain="support",
    description="Replace friendly openings/closings with formal equivalents.",
)
def more_formal(text: str) -> list[TransformResult]:
    out = text
    for op in OPENINGS_FRIENDLY:
        out = re.sub(re.escape(op), OPENINGS_FORMAL[0], out, count=1, flags=re.IGNORECASE)
    for cl in CLOSINGS_FRIENDLY:
        out = re.sub(re.escape(cl), CLOSINGS_FORMAL[0], out, count=1, flags=re.IGNORECASE)
    return [_result(text, out, "support_more_formal")]
