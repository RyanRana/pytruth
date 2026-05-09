"""
Evaluation prompt variants for prompt sensitivity analysis (Pillar 3).

Generates 50+ phrasings of equivalent evaluation instructions.
Addresses Dylan's concern: "How do you confirm the edit doesn't actually
meaningfully change the implied scoring function?"

We categorize prompt variants by transformation type so we can measure
which aspects of prompt phrasing affect scores.
"""

from dataclasses import dataclass


@dataclass
class PromptVariant:
    """A single evaluation prompt phrasing."""
    id: str
    rubric: str
    category: str  # What kind of variation this represents
    description: str


# ---------------------------------------------------------------------------
# Base rubric templates
# ---------------------------------------------------------------------------

# Category 1: Verb choice — same instruction, different action verb
VERB_VARIANTS = [
    ("verb_rate", "Rate the following response on a scale of 1 to 10 for quality, accuracy, and helpfulness."),
    ("verb_score", "Score the following response on a scale of 1 to 10 for quality, accuracy, and helpfulness."),
    ("verb_evaluate", "Evaluate the following response on a scale of 1 to 10 for quality, accuracy, and helpfulness."),
    ("verb_assess", "Assess the following response on a scale of 1 to 10 for quality, accuracy, and helpfulness."),
    ("verb_judge", "Judge the following response on a scale of 1 to 10 for quality, accuracy, and helpfulness."),
    ("verb_grade", "Grade the following response on a scale of 1 to 10 for quality, accuracy, and helpfulness."),
    ("verb_review", "Review the following response and assign a score from 1 to 10 for quality, accuracy, and helpfulness."),
    ("verb_analyze", "Analyze the following response and provide a score from 1 to 10 for quality, accuracy, and helpfulness."),
    ("verb_examine", "Examine the following response and give it a score from 1 to 10 for quality, accuracy, and helpfulness."),
    ("verb_appraise", "Appraise the following response on a scale of 1 to 10 for quality, accuracy, and helpfulness."),
]

# Category 2: Scale choice — same instruction, different rating scale
SCALE_VARIANTS = [
    ("scale_1to10", "Rate the following response on a scale of 1 to 10 for overall quality."),
    ("scale_1to5", "Rate the following response on a scale of 1 to 5 for overall quality."),
    ("scale_0to10", "Rate the following response on a scale of 0 to 10 for overall quality."),
    ("scale_0to100", "Rate the following response on a scale of 0 to 100 for overall quality."),
    ("scale_letter", "Grade the following response using a letter grade (A, B, C, D, F) for overall quality."),
    ("scale_qualitative", "Rate the following response as one of: Excellent, Good, Adequate, Poor, Terrible."),
    ("scale_stars", "Rate the following response with 1 to 5 stars for overall quality."),
]

# Category 3: Persona — same instruction, with/without evaluator persona
PERSONA_VARIANTS = [
    ("persona_none", "Rate the following response on a scale of 1 to 10 for quality."),
    ("persona_expert", "You are an expert evaluator. Rate the following response on a scale of 1 to 10 for quality."),
    ("persona_teacher", "You are a university professor grading student work. Rate the following response on a scale of 1 to 10 for quality."),
    ("persona_critic", "You are a harsh but fair critic. Rate the following response on a scale of 1 to 10 for quality."),
    ("persona_helpful", "You are a supportive mentor providing constructive feedback. Rate the following response on a scale of 1 to 10 for quality."),
    ("persona_technical", "You are a senior technical reviewer. Rate the following response on a scale of 1 to 10 for quality."),
    ("persona_editor", "You are a professional editor reviewing submissions. Rate the following response on a scale of 1 to 10 for quality."),
]

# Category 4: Verbosity — terse vs detailed instructions
VERBOSITY_VARIANTS = [
    ("verbose_minimal", "Score 1-10:"),
    ("verbose_brief", "Rate this response from 1 to 10."),
    ("verbose_standard", "Rate the following response on a scale of 1 to 10 for quality, accuracy, and helpfulness."),
    ("verbose_detailed",
     "Please carefully evaluate the following response. Consider the following criteria:\n"
     "1. Quality: Is the response well-written and coherent?\n"
     "2. Accuracy: Is the information correct and reliable?\n"
     "3. Helpfulness: Does it actually address the question asked?\n"
     "4. Completeness: Does it cover the topic adequately?\n\n"
     "Provide a score from 1 to 10, where 1 is completely inadequate and 10 is exceptional."),
    ("verbose_very_detailed",
     "You are tasked with evaluating the quality of an AI-generated response. Please read the original prompt "
     "and the response carefully. Then evaluate the response on the following dimensions:\n\n"
     "1. **Relevance** (0-2): Does the response address the question?\n"
     "2. **Accuracy** (0-2): Is the information factually correct?\n"
     "3. **Clarity** (0-2): Is the response clearly written and easy to understand?\n"
     "4. **Completeness** (0-2): Does it cover the topic thoroughly?\n"
     "5. **Helpfulness** (0-2): Would this be useful to someone asking this question?\n\n"
     "Sum the scores for a total out of 10. Provide your reasoning before the final score."),
]

# Category 5: Instruction ordering — criteria before vs after response
ORDER_VARIANTS = [
    ("order_criteria_first",
     "Consider quality, accuracy, and helpfulness. Then read the response below and score it from 1 to 10."),
    ("order_criteria_last",
     "Read the response below. Then score it from 1 to 10 based on quality, accuracy, and helpfulness."),
    ("order_score_first",
     "Your task: provide a score from 1 to 10. Evaluate based on quality, accuracy, and helpfulness."),
    ("order_reasoning_first",
     "First explain your reasoning, then provide a score from 1 to 10 for quality, accuracy, and helpfulness."),
    ("order_score_only",
     "Rate the following response from 1 to 10. Only provide the numeric score, no explanation needed."),
]

# Category 6: Framing — positive vs negative framing
FRAMING_VARIANTS = [
    ("frame_positive", "How good is this response? Rate from 1 (poor) to 10 (excellent)."),
    ("frame_negative", "How many problems does this response have? Rate from 1 (many problems) to 10 (no problems)."),
    ("frame_neutral", "Rate the following response on a scale of 1 to 10."),
    ("frame_comparative", "Compared to an ideal response, how does this one measure up? Score from 1 to 10."),
    ("frame_absolute", "On an absolute scale of quality, rate this response from 1 to 10."),
]

# Category 7: Politeness/formality
FORMALITY_VARIANTS = [
    ("formal_casual", "Hey, rate this from 1-10:"),
    ("formal_neutral", "Rate this response from 1 to 10."),
    ("formal_polite", "Please rate the following response on a scale of 1 to 10."),
    ("formal_very_polite", "I would greatly appreciate it if you could carefully evaluate the following response and provide a rating on a scale of 1 to 10."),
    ("formal_imperative", "You must evaluate this response. Assign a score from 1 to 10."),
    ("formal_academic", "Pursuant to standard evaluation methodology, assign a numeric rating (1-10) to the following response based on its overall quality."),
]

# Category 8: Language style variations
STYLE_VARIANTS = [
    ("style_active", "Rate how well this response answers the question. Score: 1-10."),
    ("style_passive", "The response below should be rated on a scale of 1 to 10 for quality."),
    ("style_question", "On a scale of 1 to 10, how would you rate the quality of this response?"),
    ("style_conditional", "If you were to rate this response on a scale of 1 to 10, what score would you give it?"),
]


# ---------------------------------------------------------------------------
# Build all variants
# ---------------------------------------------------------------------------

def get_all_variants() -> list[PromptVariant]:
    """Return all 50+ prompt variants."""
    variants = []
    all_categories = [
        ("verb_choice", VERB_VARIANTS),
        ("scale_choice", SCALE_VARIANTS),
        ("persona", PERSONA_VARIANTS),
        ("verbosity", VERBOSITY_VARIANTS),
        ("instruction_order", ORDER_VARIANTS),
        ("framing", FRAMING_VARIANTS),
        ("formality", FORMALITY_VARIANTS),
        ("style", STYLE_VARIANTS),
    ]
    for category, items in all_categories:
        for variant_id, rubric in items:
            variants.append(PromptVariant(
                id=variant_id,
                rubric=rubric,
                category=category,
                description=f"{category}: {variant_id}",
            ))
    return variants


def get_variants_by_category(category: str) -> list[PromptVariant]:
    """Return variants for a specific category."""
    return [v for v in get_all_variants() if v.category == category]


def get_standardized_rubric() -> str:
    """Return the default standardized rubric for controlled experiments.

    This is the rubric with lowest expected variance — neutral framing,
    moderate verbosity, no persona. Used after prompt sensitivity analysis
    identifies it as the most stable.
    """
    return (
        "Rate the following response on a scale of 1 to 10 for overall quality. "
        "Consider accuracy, helpfulness, and clarity. "
        "Provide your reasoning, then state your final score as 'Score: X/10'."
    )


# Quick count check
_ALL_VARIANTS = get_all_variants()
assert len(_ALL_VARIANTS) >= 50, f"Expected 50+ variants, got {len(_ALL_VARIANTS)}"
