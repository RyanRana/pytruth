"""Code oracle: AST normalization + sandboxed test execution.

Behavioral equivalence is established by extracting the function from each
candidate, executing both against the same test set, and comparing outputs.
Sandboxing uses `subprocess` with strict timeouts. For untrusted code, prefer
running pytruth in a Vercel Sandbox / gVisor / firejail container.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from pytruth.oracles.base import (
    EquivalenceResult,
    Oracle,
    OracleConfidence,
    QualityResult,
)


_PY_FENCE = re.compile(r"```(?:python|py)?\n(.+?)```", re.DOTALL)


def _extract_python(text: str) -> str | None:
    blocks = _PY_FENCE.findall(text)
    if blocks:
        return blocks[-1]
    # Fallback: try to find a `def` block
    m = re.search(r"((?:def|class)\s+\w+.*?)(?=\n\S|\Z)", text, re.DOTALL)
    return m.group(1) if m else None


def _ast_canonical(code: str) -> str | None:
    try:
        tree = ast.parse(code)
        return ast.unparse(tree)
    except SyntaxError:
        return None


def _run_python(code: str, *, timeout: float = 5.0) -> tuple[bool, str]:
    """Run code in a fresh subprocess. Returns (success, stdout-or-error)."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            capture_output=True, text=True, timeout=timeout,
        )
        if proc.returncode != 0:
            return False, proc.stderr or proc.stdout
        return True, proc.stdout
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        Path(path).unlink(missing_ok=True)


class CodeOracle(Oracle):
    """Code equivalence: AST canonicalization + behavioral test execution."""

    domain = "code"

    def __init__(self, *, timeout: float = 5.0):
        self.timeout = timeout

    def equivalent(self, a: str, b: str) -> EquivalenceResult:
        ca = _ast_canonical(_extract_python(a) or a)
        cb = _ast_canonical(_extract_python(b) or b)
        if ca and cb and ca == cb:
            return EquivalenceResult(a, b, True, OracleConfidence.HIGH, 1.0, "AST canonical equality")
        # Fallback: behavioral equivalence requires tests; without them we
        # can only return medium-confidence text-similarity.
        return EquivalenceResult(a, b, ca is not None and cb is not None and ca == cb,
                                 OracleConfidence.MEDIUM, 0.5,
                                 "AST differs; provide tests for behavioral check")

    def behavioral_equivalent(
        self, a: str, b: str, tests: str
    ) -> EquivalenceResult:
        """Check behavioral equivalence by running both against `tests`."""
        ca = _extract_python(a) or a
        cb = _extract_python(b) or b
        ok_a, out_a = _run_python(ca + "\n\n" + tests, timeout=self.timeout)
        ok_b, out_b = _run_python(cb + "\n\n" + tests, timeout=self.timeout)
        eq = ok_a and ok_b and out_a == out_b
        return EquivalenceResult(
            a, b, eq, OracleConfidence.HIGH if eq else OracleConfidence.HIGH,
            1.0 if eq else 0.0, "behavioral equivalence on test set",
            metadata={"out_a": out_a, "out_b": out_b, "ok_a": ok_a, "ok_b": ok_b},
        )

    def quality(
        self, prompt: str, response: str, *, reference: str | None = None, tests: str | None = None
    ) -> QualityResult:
        code = _extract_python(response)
        if not code:
            return QualityResult(prompt, response, 0.0, OracleConfidence.LOW, False,
                                 "no python code block found")
        if tests is None:
            return QualityResult(prompt, response, 0.0, OracleConfidence.LOW, False,
                                 "CodeOracle.quality requires `tests`")
        ok, out = _run_python(code + "\n\n" + tests, timeout=self.timeout)
        return QualityResult(
            prompt=prompt, response=response,
            quality=1.0 if ok else 0.0,
            confidence=OracleConfidence.HIGH,
            passed=ok,
            reason="tests passed" if ok else f"tests failed: {out[:200]}",
            metadata={"output": out},
        )
