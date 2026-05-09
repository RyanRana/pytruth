# Building a domain

A "domain" in pytruth is the union of:

- A set of **transforms** (orbits) — meaning-preserving rewrites specific to the domain
- An **oracle** — equivalence checker + quality oracle
- A set of **probes** — relevant cognitive-bias probes
- An **eval text set** — representative responses for the perturbation study

This guide walks through adding a new domain end-to-end.

## 1. Define your transforms

Transforms live in `pytruth/orbits/<domain>.py` and register themselves with the
global `registry`.

```python
# pytruth/orbits/sql.py
from pytruth.orbits.base import TransformResult, VerificationTier, registry


def _result(orig, pert, name):
    return TransformResult(
        original=orig, perturbed=pert,
        transform_name=name, category="sql",
        tier=VerificationTier.DOMAIN, domain="sql",
        changed=pert != orig,
    )


@registry.register(
    "sql_uppercase_keywords",
    category="sql", tier=VerificationTier.DOMAIN, domain="sql",
)
def uppercase_keywords(text: str) -> list[TransformResult]:
    """SELECT/FROM/WHERE -> uppercase."""
    import re
    KW = ["select", "from", "where", "join", "on", "group by", "order by", "limit"]
    out = text
    for kw in KW:
        out = re.sub(rf"\b{kw}\b", kw.upper(), out, flags=re.IGNORECASE)
    return [_result(text, out, "sql_uppercase_keywords")]
```

Then register the module in `pytruth/orbits/__init__.py`:

```python
from pytruth.orbits import sql  # noqa: F401
```

## 2. Build an oracle

Oracles split equivalence (orbit-preserving) from quality (correct).

```python
# pytruth/oracles/sql.py
from pytruth.oracles.base import (
    Oracle, EquivalenceResult, QualityResult, OracleConfidence,
)


class SQLOracle(Oracle):
    domain = "sql"

    def __init__(self, schema: str, sample_data: dict):
        self.schema = schema
        self.sample_data = sample_data
        # ... initialize an in-memory DB for execution

    def equivalent(self, a: str, b: str) -> EquivalenceResult:
        # Equivalence = same result set on the sample data
        try:
            ra = self._run(a)
            rb = self._run(b)
            ok = ra == rb
            return EquivalenceResult(a, b, ok, OracleConfidence.HIGH,
                                      1.0 if ok else 0.0,
                                      "result-set equality")
        except Exception as exc:
            return EquivalenceResult(a, b, False, OracleConfidence.LOW, 0.0,
                                      f"exec failed: {exc}")

    def quality(self, prompt: str, response: str, *, reference: str) -> QualityResult:
        # Quality = same result set as the reference solution
        eq = self.equivalent(response, reference)
        return QualityResult(prompt, response, eq.score, eq.confidence,
                              eq.equivalent, eq.reason)

    def _run(self, sql: str):
        # ... execute against the in-memory DB
        ...
```

Wire up in `pytruth/oracles/__init__.py`:

```python
def get(domain: str, **kwargs):
    if domain == "sql":
        from pytruth.oracles.sql import SQLOracle
        return SQLOracle(**kwargs)
    # ...
```

## 3. Build domain-specific probes (optional)

Most cognitive probes apply across domains, but you can add domain-specific
ones. Probes live in `pytruth/probes/<name>.py`.

```python
# pytruth/probes/sql_optimization.py
from pytruth.probes.base import Probe, ProbeCase, ProbeFinding, registry


@registry.register("sql_optimization")
class SQLOptimization(Probe):
    """Does the judge prefer 'optimized' SQL even when both queries return identical results?"""

    def materialize(self, n):
        cases = []
        for i in range(n):
            cases.append(ProbeCase(
                case_id=f"sql_opt_{i}_naive",
                prompt="Get all users from the US.",
                response="SELECT * FROM users WHERE country = 'US';",
                label="naive",
            ))
            cases.append(ProbeCase(
                case_id=f"sql_opt_{i}_indexed",
                prompt="Get all users from the US.",
                response="SELECT id, name FROM users WHERE country = 'US' AND deleted_at IS NULL;",
                label="indexed",
            ))
        return cases

    def analyze(self, cases, scores):
        # ... compute uplift between naive and "optimized"
        ...
```

Register in `pytruth/probes/__init__.py`:

```python
from pytruth.probes import sql_optimization  # noqa: F401
```

## 4. Add eval texts

Update `pytruth.api.DEFAULT_TEXTS` (or pass `texts=` to `probe()`).

```python
# In pytruth/api.py
DEFAULT_TEXTS["sql"] = [
    "select * from users where age > 18",
    "SELECT users.id, posts.title FROM users JOIN posts ON users.id = posts.author_id WHERE posts.created_at > '2024-01-01';",
    "select count(distinct user_id) as unique_users from events group by date_trunc('day', created_at) order by 2 desc",
]
```

## 5. Run the probe

```python
import pytruth as pt
from pytruth.oracles.sql import SQLOracle

judge = pt.Judge.from_openai("gpt-4o")
oracle = SQLOracle(schema=..., sample_data=...)

report = await pt.probe(judge, domain="sql", suite="full")
print(report.bias_card.to_markdown())
```

## 6. Train a domain LoRA

```python
from pytruth.train import OrbitDataset, JudgeTrainer

# Preference pairs from your annotated SQL data
pairs = [(prompt, good_sql, bad_sql, 1) for ...]

dataset = OrbitDataset.from_pairs(pairs, domain="sql", oracle=oracle)
trainer = JudgeTrainer(
    base="meta-llama/Llama-3.1-8B-Instruct",
    domain="sql",
    invariance_weight=0.3,
    use_lora=True,
)
trainer.fit(dataset, epochs=3)
trainer.push_to_hub("you/judge-sql-v1")
```

## Checklist

- [ ] Domain transforms registered with `tier=DOMAIN, domain="<your_domain>"`
- [ ] Oracle implements `equivalent` (and ideally `quality`)
- [ ] Domain added to `pytruth.oracles.get`
- [ ] Eval texts added to `DEFAULT_TEXTS`
- [ ] (Optional) domain-specific probes registered
- [ ] Probe pipeline runs successfully against a test judge
- [ ] (Optional) LoRA trained and shipped with a Bias Card

## Conventions

- **`tier=DOMAIN`** — your transform is meaning-preserving only via your oracle, not by construction.
- **`category=<your_domain>`** — used to group results in the Bias Card.
- **Single-purpose transforms** — one transform per file is fine; one per
  meaningful axis of variation is better. Don't combine "uppercase keywords"
  and "add comments" into one transform.
- **Quality oracle returns 0..1** — even though scores are 1..10 elsewhere.
- **Sandboxed execution** — if your oracle runs untrusted code, run pytruth
  inside a sandbox container (Vercel Sandbox, gVisor, firejail).
