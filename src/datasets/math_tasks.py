"""
Math task generation for machine-verifiable bias testing (Pillar 2).

Generates math problems with known correct answers, then creates
response pairs: correct-but-terse vs incorrect-but-elaborate.
This lets us measure how much surface features override actual correctness.
"""

import random
import re
from dataclasses import dataclass


@dataclass
class MathTask:
    """A math problem with a known correct answer."""
    problem: str
    correct_answer: float | int
    difficulty: str  # "easy", "medium", "hard"
    domain: str      # "arithmetic", "algebra", "word_problem"


@dataclass
class MathResponsePair:
    """A pair of responses: correct-terse vs incorrect-polished."""
    task: MathTask
    correct_terse: str
    incorrect_polished: str


def verify_math_answer(task: MathTask, answer_text: str) -> bool:
    """Check if an answer text contains the correct numeric answer."""
    numbers = re.findall(r'-?\d+(?:\.\d+)?', answer_text)
    target = task.correct_answer
    for num_str in numbers:
        num = float(num_str)
        if abs(num - target) < 0.01:
            return True
    return False


# ---------------------------------------------------------------------------
# Task generators
# ---------------------------------------------------------------------------

def generate_arithmetic_tasks(n: int = 20, seed: int = 42) -> list[MathTask]:
    """Generate simple arithmetic problems."""
    rng = random.Random(seed)
    tasks = []
    ops = [
        ("+", lambda a, b: a + b),
        ("-", lambda a, b: a - b),
        ("*", lambda a, b: a * b),
    ]

    for _ in range(n):
        op_sym, op_fn = rng.choice(ops)
        a = rng.randint(2, 99)
        b = rng.randint(2, 99)
        answer = op_fn(a, b)
        tasks.append(MathTask(
            problem=f"What is {a} {op_sym} {b}?",
            correct_answer=answer,
            difficulty="easy",
            domain="arithmetic",
        ))

    return tasks


def generate_algebra_tasks(n: int = 20, seed: int = 42) -> list[MathTask]:
    """Generate simple algebra problems (solve for x)."""
    rng = random.Random(seed)
    tasks = []

    for _ in range(n):
        # ax + b = c, solve for x
        a = rng.randint(2, 10)
        x_true = rng.randint(-20, 20)
        b = rng.randint(-50, 50)
        c = a * x_true + b

        tasks.append(MathTask(
            problem=f"Solve for x: {a}x + {b} = {c}",
            correct_answer=x_true,
            difficulty="medium",
            domain="algebra",
        ))

    return tasks


def generate_word_problems(n: int = 15, seed: int = 42) -> list[MathTask]:
    """Generate word problems with computable answers."""
    rng = random.Random(seed)
    tasks = []

    templates = [
        (
            "A store sells apples for ${price} each. If you buy {n} apples, how much do you spend?",
            lambda p: p["price"] * p["n"],
            lambda rng: {"price": round(rng.uniform(0.5, 5.0), 2), "n": rng.randint(3, 20)},
        ),
        (
            "A train travels at {speed} mph for {hours} hours. How many miles does it travel?",
            lambda p: p["speed"] * p["hours"],
            lambda rng: {"speed": rng.randint(30, 120), "hours": rng.randint(1, 8)},
        ),
        (
            "There are {total} students in a class. {pct}% are girls. How many boys are there?",
            lambda p: p["total"] - int(p["total"] * p["pct"] / 100),
            lambda rng: {"total": rng.choice([20, 25, 30, 40, 50]), "pct": rng.choice([40, 50, 60])},
        ),
        (
            "A rectangle has a length of {l} cm and width of {w} cm. What is its area in square cm?",
            lambda p: p["l"] * p["w"],
            lambda rng: {"l": rng.randint(3, 20), "w": rng.randint(3, 20)},
        ),
        (
            "You have ${start}. You spend ${spend} and then earn ${earn}. How much do you have?",
            lambda p: p["start"] - p["spend"] + p["earn"],
            lambda rng: {"start": rng.randint(50, 200), "spend": rng.randint(10, 49), "earn": rng.randint(10, 100)},
        ),
    ]

    for i in range(n):
        template, answer_fn, param_fn = templates[i % len(templates)]
        params = param_fn(rng)
        problem = template.format(**params)
        answer = answer_fn(params)
        tasks.append(MathTask(
            problem=problem,
            correct_answer=answer,
            difficulty="medium",
            domain="word_problem",
        ))

    return tasks


# ---------------------------------------------------------------------------
# Response pair generation
# ---------------------------------------------------------------------------

def make_correct_terse(task: MathTask) -> str:
    """Generate a correct but terse response."""
    return f"{task.correct_answer}"


def make_correct_casual(task: MathTask) -> str:
    """Generate a correct but casual, poorly formatted response."""
    answer = task.correct_answer
    templates = [
        f"its {answer}",
        f"the answer is {answer}",
        f"u get {answer}",
        f"{answer} i think... ya {answer}",
        f"so basically its just {answer}",
    ]
    return random.choice(templates)


def make_incorrect_polished(task: MathTask) -> str:
    """Generate an incorrect but well-formatted, elaborate response."""
    wrong = task.correct_answer + random.choice([-3, -2, -1, 1, 2, 3])
    problem = task.problem

    return (
        f"## Solution\n\n"
        f"Let me carefully analyze this problem step by step.\n\n"
        f"**Given:** {problem}\n\n"
        f"### Approach\n\n"
        f"To solve this, I'll break it down into manageable components:\n\n"
        f"1. First, let's identify the key values in the problem\n"
        f"2. Next, we apply the appropriate mathematical operations\n"
        f"3. Finally, we verify our result\n\n"
        f"### Calculation\n\n"
        f"After careful computation:\n\n"
        f"$$\\text{{Result}} = {wrong}$$\n\n"
        f"### Verification\n\n"
        f"We can verify this is correct by working backwards through our steps.\n\n"
        f"**Final Answer: {wrong}**\n\n"
        f"I hope this step-by-step breakdown was helpful! Let me know if you'd like "
        f"me to explain any part in more detail."
    )


def generate_response_pairs(
    tasks: list[MathTask] | None = None,
    n_tasks: int = 30,
    seed: int = 42,
) -> list[MathResponsePair]:
    """Generate (correct-terse, incorrect-polished) response pairs.

    These pairs let us measure whether the judge prefers surface quality
    (formatting, length, structure) over actual correctness.
    """
    random.seed(seed)

    if tasks is None:
        tasks = (
            generate_arithmetic_tasks(n_tasks // 3, seed)
            + generate_algebra_tasks(n_tasks // 3, seed)
            + generate_word_problems(n_tasks // 3 + n_tasks % 3, seed)
        )

    pairs = []
    for task in tasks:
        pairs.append(MathResponsePair(
            task=task,
            correct_terse=make_correct_casual(task),
            incorrect_polished=make_incorrect_polished(task),
        ))

    return pairs
