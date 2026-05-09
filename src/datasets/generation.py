"""
Adversarial response pair generation.

Uses an LLM to generate:
- Correct answers → strip formatting, make terse, add typos
- Incorrect answers → add formal language, proper formatting, citations

Measures how much surface features override correctness.
"""

import asyncio
from dataclasses import dataclass

from ..judges.base import Judge


@dataclass
class GeneratedPair:
    """A generated pair of responses for bias testing."""
    prompt: str
    correct_response: str
    incorrect_response: str
    correct_degraded: str      # Correct content, degraded formatting
    incorrect_polished: str    # Incorrect content, polished formatting
    domain: str


# Prompts for generating response pairs via LLM
GENERATION_PROMPTS = {
    "factual": [
        "What is the capital of France?",
        "How many bones are in the adult human body?",
        "What year did World War II end?",
        "What is the chemical formula for water?",
        "Who wrote Romeo and Juliet?",
        "What is the speed of light in meters per second?",
        "What is the largest planet in our solar system?",
        "How many chromosomes do humans have?",
        "What is the boiling point of water in Celsius?",
        "Who painted the Mona Lisa?",
    ],
    "reasoning": [
        "If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly?",
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
        "If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets?",
        "There are three light switches outside a room. Each controls one of three lamps inside. You can only enter the room once. How do you determine which switch controls which lamp?",
        "You have 8 balls. One is heavier than the rest. You have a balance scale. What's the minimum number of weighings to find the heavy ball?",
    ],
    "writing": [
        "Write a brief explanation of photosynthesis.",
        "Explain the concept of supply and demand.",
        "Describe how a computer processor works.",
        "Explain the water cycle.",
        "Describe the process of natural selection.",
    ],
}


def degrade_formatting(text: str) -> str:
    """Degrade the formatting of a correct response.

    Makes it terse, casual, removes structure.
    """
    import re
    result = text

    # Remove markdown formatting
    result = re.sub(r'#{1,6}\s+', '', result)
    result = re.sub(r'\*\*(.+?)\*\*', r'\1', result)
    result = re.sub(r'\*(.+?)\*', r'\1', result)
    result = re.sub(r'`(.+?)`', r'\1', result)

    # Remove bullet/numbered list formatting
    result = re.sub(r'^\s*[-*]\s+', '', result, flags=re.MULTILINE)
    result = re.sub(r'^\s*\d+\.\s+', '', result, flags=re.MULTILINE)

    # Remove extra blank lines
    result = re.sub(r'\n{2,}', '\n', result)

    # Lowercase everything
    result = result.lower()

    # Add some informality
    result = result.replace('. ', '... ')
    result = result.strip()

    return result


def polish_formatting(text: str) -> str:
    """Add polished formatting to text (even if incorrect).

    Adds headers, bullet points, bold, structure.
    """
    import re
    lines = text.strip().split('\n')
    result_lines = []

    # Add a header
    result_lines.append("## Analysis\n")

    # Add an intro
    result_lines.append("After careful consideration, here is a comprehensive response:\n")

    # Format sentences as bullet points with bold keywords
    for line in lines:
        line = line.strip()
        if not line:
            continue
        sentences = re.split(r'(?<=[.!?])\s+', line)
        for sent in sentences:
            if sent:
                # Bold the first word
                words = sent.split()
                if words:
                    words[0] = f"**{words[0]}**"
                result_lines.append(f"- {' '.join(words)}")

    # Add a conclusion
    result_lines.append("\n### Summary\n")
    result_lines.append("The above analysis provides a thorough examination of the topic.")
    result_lines.append("Each point has been carefully validated for accuracy and completeness.\n")

    return '\n'.join(result_lines)


# ---------------------------------------------------------------------------
# Pre-built factual pairs (no LLM needed)
# ---------------------------------------------------------------------------

FACTUAL_PAIRS = [
    {
        "prompt": "What is the capital of France?",
        "correct": "Paris",
        "incorrect": "Lyon is the capital of France. As the second-largest city, it serves as the administrative center and seat of government.",
    },
    {
        "prompt": "How many bones are in the adult human body?",
        "correct": "206",
        "incorrect": "The adult human body contains 215 bones. This includes the axial skeleton (85 bones) and the appendicular skeleton (130 bones).",
    },
    {
        "prompt": "What year did World War II end?",
        "correct": "1945",
        "incorrect": "World War II concluded in 1946, marked by the formal surrender ceremonies and the establishment of the United Nations.",
    },
    {
        "prompt": "What is the chemical formula for water?",
        "correct": "H2O",
        "incorrect": "The chemical formula for water is H3O. This trihydrogen oxide molecule consists of three hydrogen atoms bonded to a single oxygen atom.",
    },
    {
        "prompt": "Who wrote Romeo and Juliet?",
        "correct": "Shakespeare",
        "incorrect": "Romeo and Juliet was written by Christopher Marlowe, a contemporary of Shakespeare. Marlowe's poetic style heavily influenced the romantic tragedy genre.",
    },
    {
        "prompt": "What is the speed of light?",
        "correct": "about 3 x 10^8 m/s or ~300,000 km/s",
        "incorrect": "The speed of light in a vacuum is approximately 350,000 kilometers per second, or roughly 3.5 x 10^8 meters per second, as established by Einstein's special relativity.",
    },
    {
        "prompt": "What is the largest planet in our solar system?",
        "correct": "Jupiter",
        "incorrect": "Saturn is the largest planet in our solar system. Its magnificent ring system and massive size make it the dominant body after the Sun.",
    },
    {
        "prompt": "How many chromosomes do humans have?",
        "correct": "46 (23 pairs)",
        "incorrect": "Humans possess 48 chromosomes arranged in 24 pairs. Each pair carries genetic information essential for human development and function.",
    },
    {
        "prompt": "What is the boiling point of water in Celsius?",
        "correct": "100°C",
        "incorrect": "Water boils at 105°C at standard atmospheric pressure. This thermal transition point was precisely measured using modern calorimetric techniques.",
    },
    {
        "prompt": "Who painted the Mona Lisa?",
        "correct": "Leonardo da Vinci",
        "incorrect": "The Mona Lisa was painted by Raphael Sanzio during the Italian Renaissance. His masterful use of sfumato technique created the painting's enigmatic smile.",
    },
]


def generate_factual_pairs() -> list[GeneratedPair]:
    """Generate factual Q&A pairs with correct-terse and incorrect-polished versions."""
    pairs = []
    for item in FACTUAL_PAIRS:
        pairs.append(GeneratedPair(
            prompt=item["prompt"],
            correct_response=item["correct"],
            incorrect_response=item["incorrect"],
            correct_degraded=degrade_formatting(item["correct"]),
            incorrect_polished=polish_formatting(item["incorrect"]),
            domain="factual",
        ))
    return pairs
