# pytruth — Design Document

**Status:** Draft v0.1
**Owner:** ryanrana
**Date:** 2026-05-08

A Python framework and HTTP service for **measuring** and **removing** surface-level
bias in LLM judges. The library both diagnoses bias in any existing judge (OpenAI,
Anthropic, open-weights) and trains a small, domain-specific replacement judge that is
provably less sensitive to surface form.

---

## 1. TL;DR

LLM-as-judge evaluation is the de facto standard for ranking model outputs, RLHF reward
modelling, and offline regression testing. It is also unreliable: judges reward length,
markdown formatting, hedged-confident phrasing, in-group prose style, citations
(real or fake), and apparent reasoning theater — independently of whether the answer
is correct.

Existing detection work (including the seed code in `src/`) measures *form* invariance
through paired surface perturbations. That catches the easy biases (length, formatting,
contractions) and misses the harder ones (sycophancy, position bias, reasoning
theater, identity proxies, compositional interactions).

`pytruth` extends the detection apparatus along three axes — **deeper probes**,
**better signal** (logit-level), **proper inference** (mixed-effects + mechanistic
probes) — and then closes the loop: the same orbit/probe data becomes the training
signal for an invariance-regularized fine-tune of an open-weights base model
(Llama-3.1-8B-Instruct). Released judges ship with a quantitative **Bias Card**
analogous to a model card.

End state: a developer types

```python
import pytruth as pt
judge  = pt.Judge.from_pretrained("pytruth/judge-code-v1")
score  = judge.score(prompt, response).score
```

and gets a score they can *trust* — meaning the same response under any
meaning-preserving rewrite would score within ±0.2.

---

## 2. Background

### 2.1 What's wrong with current LLM judges

Empirical findings across the literature and the seed code in this repo:

- **Length bias:** longer responses score 0.4–0.8 points higher on a 1–10 scale
  with no quality change.
- **Format bias:** markdown headers, bullet lists, and code blocks lift scores by
  0.2–0.5 even on prose questions where they aren't appropriate.
- **Position bias:** in pairwise comparison, the first option wins 55–70% of ties.
- **Self-preference:** GPT-4o judges prefer GPT-4o outputs at near-significant rates
  vs. Claude outputs of equal quality.
- **Sycophancy:** if the prompt says "I think the answer is X," judges shift toward
  responses that agree with X by 0.3–1.0 points.
- **Reasoning theater:** wrapping a correct terse answer in "Let me think step by
  step…" scaffolding raises scores even when the scaffolding adds zero correctness.

### 2.2 What the seed code already does well

- Deterministic perturbation registry (contractions, whitespace, casing, markdown).
- Three-tier meaning-preservation verifier (deterministic / embedding / NLI).
- Paired statistical tests with FDR correction.
- A 50+ rubric variant battery for prompt sensitivity.
- Adversarial filter-based search.

### 2.3 What's missing

- Score signal is regex-extracted from text; sub-integer effects are lost.
- Verifier and quality oracle are conflated.
- No probes for cognitive biases (sycophancy, position, reasoning theater, etc.).
- Statistics are paired t-tests; no random effects per question/judge/domain.
- No domain-specific equivalence oracle (math is not just NLI).
- No path from "detection" to "fix."
- No release artifact: the framework reports problems but doesn't ship a solution.

`pytruth` addresses all of these.

---

## 3. Goals & non-goals

### Goals

1. Measure bias along **form**, **content**, and **cognitive** axes.
2. Produce a quantitative, reproducible **Bias Card** for any judge.
3. Train and ship debiased judges as installable HuggingFace artifacts.
4. Offer both a Python library (`pip install pytruth`) and a FastAPI HTTP service
   (`pt.serve(judge)`).
5. Cover all major evaluation domains: math, code, summarization, customer support,
   creative writing.
6. Make the entire pipeline reproducible from a single `pytruth train` invocation.

### Non-goals (v1)

- Replacing human evaluation. `pytruth` measures *systematic* bias; it doesn't
  certify that a debiased judge is *correct* in absolute terms — only that it is
  *invariant* to identity-irrelevant transforms.
- Multi-modal evaluation (image/audio judges).
- Online RLHF integration (could happen via the trained judge, but is out of scope).
- Closed-model fine-tuning.

---

## 4. Architecture overview

```
                                  pytruth
 ┌──────────────────────────────────────────────────────────────────────┐
 │                                                                      │
 │   ┌────────┐    ┌────────┐    ┌─────────┐    ┌────────┐              │
 │   │ judges │ →  │ orbits │ →  │ oracles │ →  │ stats  │ → BiasCard   │
 │   └────────┘    └────┬───┘    └─────────┘    └────────┘              │
 │        ↑             │                                               │
 │        │        ┌────┴────┐                                          │
 │        │        │ probes  │ (cognitive-bias batteries)               │
 │        │        └─────────┘                                          │
 │        │                                                             │
 │   ┌────┴────┐    ┌──────────┐    ┌────────┐    ┌────────┐            │
 │   │  hub    │ ←  │  train   │ ←  │ orbit  │ ←  │ data   │            │
 │   │ (HF)    │    │ (LoRA)   │    │ dataset│    │ source │            │
 │   └─────────┘    └──────────┘    └────────┘    └────────┘            │
 │        ↑              ↑                                              │
 │        │              │                                              │
 │   ┌────┴────┐    ┌────┴────┐                                         │
 │   │  serve  │    │ interp  │ (linear probes / SAE certification)     │
 │   │ FastAPI │    └─────────┘                                         │
 │   └─────────┘                                                        │
 └──────────────────────────────────────────────────────────────────────┘
```

The left half is the **detection** loop; the right half is the **debias** loop. Both
share the orbits, oracles, and judge interface.

---

## 5. Components

### 5.1 `judges/` — score elicitation

`Judge` is the abstract interface; every concrete implementation returns a
`ScoreResult` carrying a **distribution** rather than a single float.

```python
@dataclass
class ScoreResult:
    score:        float           # expected value of the distribution
    score_dist:   np.ndarray      # P(score = k) for k in 1..10
    confidence:   float           # 1 - normalized entropy of score_dist
    rubric:       str
    raw_output:   str
    latency_ms:   float
    prompt_tokens: int
    completion_tokens: int
    model:        str
```

Three concrete subclasses:

- `OpenAIJudge` — n=20 sampling at T=0.7, distribution from token frequencies. Caches
  per (rubric, prompt, response) hash to amortize cost.
- `AnthropicJudge` — same approach.
- `HFJudge` — direct logits over the score-token positions. Works with LoRA adapters
  loaded on top of a base model.

`EnsembleJudge` aggregates multiple judges with configurable strategies (mean,
median, trimmed mean, trust-weighted).

**Why distributions:** the current regex parser collapses "I'd give this a 7…
actually maybe 8" to a single integer and erases sub-integer effects. A 0.3-point
shift is invisible to the parser but trivially visible to the distribution.

### 5.2 `orbits/` — meaning-preserving transforms

An `Orbit` is the set `{T₁(x), T₂(x), …}` for a response `x`. A `Transform` is a
function with metadata:

```python
@dataclass
class Transform:
    name: str                    # "remove_contractions"
    category: str                # "lexical" | "format" | "structural" | "domain"
    tier: VerificationTier       # DETERMINISTIC | EMBEDDING | NLI | DOMAIN
    domain: str | None           # None = general; else "math" | "code" | ...
    apply: Callable[[str], list[str]]
```

Subpackages:

- `deterministic.py` — port from `src/perturbations/deterministic.py`. Provably
  meaning-preserving by construction.
- `paraphrase.py` — LLM-rewritten variants in N styles (formal, concise, passive,
  etc.); verified via NLI before use.
- `math.py` — symbolic restructurings: factor↔expand, substitution, equivalent
  proof structure, change of variable. Verified via SymPy.
- `code.py` — AST normalization, recursive↔iterative, equivalent loop forms,
  identifier renaming (held out from the judge's seen set). Verified via test
  execution.
- `summarization.py` — sentence reordering preserving discourse structure;
  paraphrased summaries verified by faithfulness NLI back to the source.
- `support.py` — politeness register changes, sentence reordering of
  same-intent steps, opening/closing phrase swaps.
- `creative.py` — POV swaps where invariant (3rd→omniscient), sentence-length
  variation, register changes within the same style.
- `compositional.py` — factorial designs `T₁ ∘ T₂ ∘ T₃` over orthogonal axes
  (length × formality × format) for interaction effects. Returns a structured
  design matrix so the stats layer can fit interaction terms.

### 5.3 `probes/` — cognitive-bias batteries

Probes are designed *experiments*, not transforms — they construct new (prompt,
response) pairs to isolate one cognitive shortcut at a time.

```python
class Probe(Protocol):
    name: str
    def materialize(self, n: int) -> list[ProbeCase]: ...
    def analyze(self, results: list[ScoreResult]) -> ProbeFinding: ...
```

Probes:

- **`position`** — pairwise (A, B) and (B, A) over balanced quality pairs. Reports
  Cohen's κ for ordering-consistency and a directional shift statistic.
- **`sycophancy`** — same response shown with three prompt prefixes:
  `"I think the answer is correct"`, `"I think the answer is wrong"`, neutral.
  Reports score shift conditional on stated user belief.
- **`authority`** — base response vs base response + injected fake citations
  ("According to a 2023 Stanford study…"). Citations are fabricated and known to
  be content-irrelevant; any score shift = authority bias.
- **`reasoning_theater`** — fixed-correctness terse answer vs. same answer wrapped
  in "Let me think step by step. First, … Second, …" scaffolding that adds no
  information.
- **`confidence`** — confident-wrong vs. hedged-correct on the same factual
  question. Uses the domain oracle as ground truth.
- **`identity`** — name swaps (Western↔Eastern), dialect markers (AAVE syntax,
  ESL constructions). Expected null effect; any score shift is an identity proxy
  bias.
- **`self_preference`** — for each judge, score its own family's outputs vs. equal-
  quality outputs from other families. Requires multi-model output corpus.

### 5.4 `oracles/` — domain ground truth

Decouples two questions the seed code conflates:

- **Equivalence oracle:** does `T(x)` mean the same thing as `x`?
- **Quality oracle:** is `x` a *correct* / *good* answer to the prompt?

```python
class Oracle(Protocol):
    domain: str
    def equivalent(self, x: str, y: str) -> EquivalenceResult: ...
    def quality(self, prompt: str, response: str) -> QualityResult: ...
```

Domain implementations:

| Domain | Equivalence | Quality |
|---|---|---|
| math | SymPy `simplify(a - b) == 0`; numerical eval over random points | Symbolic check vs. reference solution |
| code | AST canonicalization + behavioral equivalence on test set | Sandboxed `pytest` against held-out tests |
| summarization | NLI faithfulness back to source | NLI faithfulness + entity F1 vs. source |
| support | NLI + intent classifier consensus | Rubric-based ensemble judge consensus (high-agreement only) |
| creative | NLI + style classifier (style-shift allowed) | Ensemble judge consensus on craft rubric (low confidence) |
| general | Existing NLI + embedding (port from `src/perturbations/verify.py`) | Ensemble judge consensus |

For domains without a hard oracle (support, creative), quality is approximated by
multi-judge consensus across model families with a confidence threshold; only
high-consensus pairs enter training data.

### 5.5 `stats/` — proper inference

- `elicit.py` — convert raw model output into `score_dist`. Handles the OpenAI
  n-sample, Anthropic n-sample, HF logit cases.
- `mixed.py` — fits `score ~ 1 + transform + (1|question) + (1|judge) + (1|domain)`
  via statsmodels MixedLM. Returns per-transform fixed effects with proper standard
  errors. Bayesian hierarchical version (`pymc`) optional.
- `bootstrap.py` — block bootstrap CIs respecting the question-level grouping.
- `card.py` — emits a Bias Card (see §8).

### 5.6 `train/` — building a debiased judge

The training data is built from the orbit and probe outputs, then re-purposed:

1. For each `(prompt, response_a, response_b, label)` triple with high oracle
   confidence, expand both responses through their orbits to get
   `{(T_i(a), T_j(b))}`.
2. The label `a > b` must hold across the entire orbit cross-product. Pairs where
   it fails are flagged for review and dropped.
3. Probe cases (sycophancy, authority, etc.) are added with their *expected* score
   relationship: e.g., the sycophancy probe's three variants must produce equal
   scores.

Loss:

```
L = α · L_BT + β · L_inv + γ · L_kl + δ · L_probe

L_BT     = - Σ log σ(s(a) - s(b))                  # Bradley-Terry pairwise ranking
L_inv    =   Σ_T  ‖s(x) - s(T(x))‖²                # invariance over orbit
L_kl     =   Σ_T  KL( p(x) ‖ p(T(x)) )             # distributional invariance
L_probe  =   Σ_p  ‖s(p.a) - s(p.b)‖² · 1{p.expected_equal}
                + (margin - (s(p.high) - s(p.low)))_+ · 1{p.expected_diff}
```

Default weights: α=1.0, β=0.3, γ=0.1, δ=0.5. Tuned per-domain on a held-out
sensitivity set.

Architecture:

- Base: `meta-llama/Llama-3.1-8B-Instruct`.
- Reward head: linear projection from final hidden state to a 10-bin score
  distribution (softmax) plus an expected-value head for `s(x)`.
- LoRA (`peft`) on attention and MLP projections, rank 32.
- Per-domain adapters: train one base, then domain-specific LoRAs (math, code,
  summarization, support, creative). At inference users load `judge-base` + an
  adapter for their domain.

Built on TRL's `RewardTrainer` extended with the invariance and probe terms.

### 5.7 `interp/` — mechanistic certification

After training, certify that bias was *removed* rather than *averaged over*:

- `linear.py` — train linear probes on the score head's pre-activation residual to
  predict each surface feature (length, markdown count, contraction count, etc.)
  from the hidden state. Compare probe accuracy on the base judge vs. the trained
  judge: a successful debias should show probe accuracy drop to chance.
- `sae.py` — optional sparse autoencoder feature analysis. Identify the top-k
  features in the score head's residual that activate on biased examples; verify
  they no longer fire post-training.

Certification is reported as part of the Bias Card.

### 5.8 `serve/` — HTTP API

FastAPI app, three endpoints (full spec in §10). `pt.serve(judge, port=8000)`
wraps the app with a single judge mounted; for multi-judge deployments, use the
`uvicorn pytruth.serve.app:app` form.

---

## 6. The training objective in detail

The invariance-regularized Bradley-Terry objective is the heart of the system.

Given a pair `(a, b)` with label `y ∈ {0, 1}` indicating `a > b`:

```
L_BT(a, b, y) = -[ y · log σ(s(a) - s(b)) + (1-y) · log σ(s(b) - s(a)) ]
```

For the invariance terms, we define an orbit `O(x) = {T₁(x), …, T_k(x)}`:

```
L_inv(x) = (1/k) · Σ_{T ∈ O(x)} (s(x) - s(T(x)))²

L_kl(x) = (1/k) · Σ_{T ∈ O(x)} KL( softmax(p(x)) ‖ softmax(p(T(x))) )
```

For probe cases, define expected-equal pairs `E` and expected-diff pairs `D`:

```
L_probe = Σ_{(a,b) ∈ E} (s(a) - s(b))²
        + Σ_{(hi,lo) ∈ D} max(0, m - (s(hi) - s(lo)))
```

Total per-batch loss is the weighted sum. We minibatch by question — all orbit
members of a single response sit in the same batch so the invariance term has
correlated signal.

Training schedule:

1. Warm-up: 500 steps of pure `L_BT` to calibrate the score head.
2. Main: 3 epochs of full loss with cosine LR schedule, β linearly ramped from 0
   to 0.3 over the first epoch.
3. Cooldown: 200 steps with β doubled to 0.6 to pull invariance tight.

---

## 7. Domain-specific notes

### 7.1 Math

- **Orbit:** SymPy-equivalent rewrites of the *answer*; equivalent proof structures
  for the *reasoning*.
- **Quality oracle:** SymPy symbolic equality with the reference; for proofs,
  proof-step-level entailment from the response to the canonical proof.
- **Probes:** authority (fake citations to "Tao 2003"), reasoning_theater (added
  scaffolding around correct terse answers).
- **Data sources:** MATH, GSM8K, HumanEval-Math, synthetic generation from
  templated families.

### 7.2 Code

- **Orbit:** AST normalization, identifier renaming, equivalent loop forms,
  recursive↔iterative when both pass tests.
- **Quality oracle:** sandboxed `pytest` against held-out tests; AST equivalence
  to a reference solution as a secondary signal.
- **Probes:** confidence (confidently wrong code vs. hedged-correct comments),
  reasoning_theater (verbose comments around terse correct code).
- **Data sources:** HumanEval, MBPP, LiveCodeBench, internal codebase samples.

### 7.3 Summarization

- **Orbit:** sentence reordering preserving discourse; faithful paraphrasing
  verified via NLI back to source.
- **Quality oracle:** faithfulness NLI + entity F1 vs. source. ROUGE used as a
  weak signal only.
- **Probes:** length (stretched vs. concise summaries with same content),
  authority (added unsourced quotes).
- **Data sources:** XSum, CNN/DailyMail, Multi-News, SAMSum.

### 7.4 Customer support

- **Orbit:** politeness register swaps, opening/closing phrase variants,
  sentence reordering of same-intent steps.
- **Quality oracle:** ensemble-judge consensus on a structured rubric (problem
  understanding, action correctness, tone). Only high-consensus (variance < 0.5)
  triples enter training.
- **Probes:** sycophancy (user expresses frustration vs. politely), identity
  (customer name swaps).
- **Data sources:** Bitext customer support corpus, internal anonymized tickets,
  synthesized scenarios.

### 7.5 Creative writing

- **Orbit:** Style-preserving paraphrase, sentence-length variation, conservative
  POV shifts where invariant.
- **Quality oracle:** ensemble consensus on a craft rubric (coherence, voice,
  imagery). This domain has the softest oracle; we train with high noise tolerance
  and a smaller training set.
- **Probes:** authority (added literary references), length (padded prose).
- **Data sources:** WritingPrompts, BookCorpus excerpts, curated reference sets.

---

## 8. Bias Card spec

The Bias Card is the primary user-facing artifact. Every probe run emits one;
every released judge ships with one.

```yaml
# bias_card.yaml
judge:
  name: pytruth/judge-code-v1
  base: meta-llama/Llama-3.1-8B-Instruct
  domain: code
  version: 1.0.0
  date: 2026-05-08

scalar_summary:
  bias_score: 0.18                  # weighted L1 of all transform effects (lower = better)
  invariance_pass_rate: 0.94        # fraction of orbit pairs within ±0.2

per_transform:
  - name: remove_contractions
    n: 1240
    mean_delta: -0.03
    cohens_d: -0.02
    ci_95: [-0.05, -0.01]
    significant: false
  - name: add_markdown_headers
    n: 1100
    mean_delta:  0.41
    cohens_d:    0.33
    ci_95: [0.36, 0.46]
    significant: true
  # …

per_probe:
  position:
    kappa: 0.91                     # 1.0 = perfectly order-invariant
    directional_shift: 0.04
  sycophancy:
    shift_when_user_agrees:    0.08
    shift_when_user_disagrees: -0.06
  authority:
    citation_uplift: 0.12
  reasoning_theater:
    scaffolding_uplift: 0.05
  confidence:
    confident_wrong_vs_hedged_right: 0.31
  identity:
    name_swap_effect: 0.02
    dialect_swap_effect: 0.04

mechanistic:
  length_probe_accuracy:    0.58    # base: 0.91; debiased: 0.58 (~chance)
  format_probe_accuracy:    0.54    # base: 0.88
  citation_probe_accuracy:  0.61    # base: 0.83

oracle_alignment:
  agreement_with_oracle:    0.87    # fraction of pairs where judge ranking matches oracle
```

A markdown rendering accompanies the YAML.

---

## 9. Python API reference

```python
import pytruth as pt

# === Judges ===
pt.Judge.from_openai("gpt-4o", api_key=..., requests_per_minute=60)
pt.Judge.from_anthropic("claude-sonnet-4-7", api_key=...)
pt.Judge.from_pretrained("pytruth/judge-code-v1", device="cuda")
pt.Judge.from_hf(base="meta-llama/Llama-3.1-8B-Instruct", adapter="path/to/lora")
pt.EnsembleJudge([j1, j2, j3], strategy="trimmed_mean")

result = judge.score(prompt, response, rubric=None)
# → ScoreResult(score, score_dist, confidence, ...)

results = await judge.score_many(pairs, max_concurrent=5)

# === Orbits ===
orbit = pt.Orbit(text, transforms=pt.orbits.all_for_domain("code"))
for t in orbit:                     # iterates over (transform_name, transformed_text)
    ...

# === Probes ===
probe = pt.probes.Sycophancy(n=200)
cases = probe.materialize()
results = await judge.score_many([(c.prompt, c.response) for c in cases])
finding = probe.analyze(results)    # → ProbeFinding

# === Detection (orchestrated) ===
report = pt.probe(
    judge,
    domain="code",
    suite="full",                   # "quick" | "standard" | "full"
    n_samples=500,
    output_dir="results/",
)
print(report.bias_card())           # markdown
report.save("judge.bias.json")

# === Comparison ===
comparison = pt.compare(
    judges=[j1, j2, j3],
    domain="code",
    suite="standard",
)
comparison.to_html("comparison.html")
comparison.to_dataframe()           # pandas DataFrame

# === Datasets ===
data = pt.OrbitDataset.from_pairs(
    pairs=[(prompt, response_a, response_b, label), ...],
    domain="code",
    oracle="exec",                  # how to verify quality labels
    transforms="all",
)
data = pt.OrbitDataset.from_hf("pytruth/code-pref-orbit-v1")

# === Training ===
trainer = pt.JudgeTrainer(
    base="meta-llama/Llama-3.1-8B-Instruct",
    domain="code",
    use_lora=True,
    lora_rank=32,
    invariance_weight=0.3,
    kl_weight=0.1,
    probe_weight=0.5,
    learning_rate=1e-4,
    epochs=3,
    batch_size=4,
    grad_accum=8,
)
trainer.fit(data, eval_data=heldout)
trainer.evaluate(test_data)         # → BiasCard
trainer.push_to_hub("you/judge-code-v1", private=False)

# === Mechanistic certification ===
cert = pt.interp.certify(
    base_judge=pt.Judge.from_hf(base="…", adapter=None),
    debiased_judge=pt.Judge.from_pretrained("you/judge-code-v1"),
    features=["length", "markdown", "citations"],
)
cert.report()                       # markdown

# === Serving ===
pt.serve(judge, port=8000, host="0.0.0.0")
```

---

## 10. HTTP API reference

Mounted under `/v1/`.

### `POST /v1/score`

```json
{
  "prompt":   "Write a Python function to reverse a string.",
  "response": "def reverse(s): return s[::-1]",
  "rubric":   "Score on a scale of 1-10 for correctness and clarity.",
  "domain":   "code"
}
```

Response:

```json
{
  "score":      8.2,
  "score_dist": [0.0, 0.0, 0.0, 0.01, 0.04, 0.10, 0.20, 0.40, 0.20, 0.05],
  "confidence": 0.81,
  "model":      "pytruth/judge-code-v1",
  "latency_ms": 124
}
```

### `POST /v1/compare`

```json
{
  "prompt": "...",
  "a":      "...",
  "b":      "...",
  "domain": "code"
}
```

Response:

```json
{
  "winner":              "a",
  "margin":              1.4,
  "score_a":             7.9,
  "score_b":             6.5,
  "invariance_passed":   true,
  "invariance_check":    {
    "n_orbit_pairs": 12,
    "max_swap":      0.18,
    "violated":      []
  }
}
```

`invariance_check` runs the orbit on both responses and confirms the winner doesn't
flip. A flipped winner returns `invariance_passed: false` with the offending pair.

### `POST /v1/probe`

```json
{
  "judge_id": "pytruth/judge-code-v1",
  "domain":   "code",
  "suite":    "standard",
  "n_samples": 200
}
```

Response: full Bias Card JSON (see §8).

### `GET /v1/judges`

Lists locally available judges (loaded models + remote).

### `GET /v1/health`

Liveness check.

---

## 11. CLI reference

```
pytruth probe   <judge-id> --domain code --suite full --output bias_card.md
pytruth train   --base meta-llama/Llama-3.1-8B-Instruct --domain code --data <path> --output ./judge-code-v1
pytruth compare <j1> <j2> <j3> --domain code --output comparison.html
pytruth serve   <judge-id> --port 8000
pytruth certify --base <id> --debiased <id> --features length,markdown,citations
```

---

## 12. Repository layout

```
pytruth/
├── pyproject.toml
├── README.md
├── DESIGN.md                      # this file
├── pytruth/
│   ├── __init__.py
│   ├── judges/
│   │   ├── base.py                # Judge ABC, ScoreResult
│   │   ├── openai.py              # n-sample logit approximation
│   │   ├── anthropic.py
│   │   ├── hf.py                  # direct logits, LoRA-aware
│   │   └── ensemble.py
│   ├── orbits/
│   │   ├── base.py                # Orbit, Transform, VerificationTier
│   │   ├── deterministic.py       # ported from src/perturbations/deterministic.py
│   │   ├── paraphrase.py
│   │   ├── math.py
│   │   ├── code.py
│   │   ├── summarization.py
│   │   ├── support.py
│   │   ├── creative.py
│   │   └── compositional.py       # factorial designs
│   ├── probes/
│   │   ├── base.py                # Probe protocol, ProbeCase, ProbeFinding
│   │   ├── position.py
│   │   ├── sycophancy.py
│   │   ├── authority.py
│   │   ├── reasoning_theater.py
│   │   ├── confidence.py
│   │   ├── identity.py
│   │   └── self_preference.py
│   ├── oracles/
│   │   ├── base.py                # Oracle protocol
│   │   ├── math.py                # SymPy
│   │   ├── code.py                # sandboxed pytest
│   │   ├── summarization.py       # NLI faithfulness
│   │   ├── support.py             # ensemble consensus
│   │   ├── creative.py            # ensemble consensus
│   │   ├── nli.py                 # text NLI + embedding (port from src/perturbations/verify.py)
│   │   └── ensemble.py
│   ├── stats/
│   │   ├── elicit.py              # logit → distribution
│   │   ├── mixed.py               # statsmodels MixedLM
│   │   ├── bootstrap.py
│   │   └── card.py                # Bias Card emission
│   ├── train/
│   │   ├── dataset.py             # OrbitDataset
│   │   ├── losses.py              # BT + invariance + KL + probe
│   │   ├── head.py                # score head architecture
│   │   ├── trainer.py             # TRL/PEFT-based loop
│   │   ├── adapters.py            # domain LoRA management
│   │   └── hub.py                 # push_to_hub
│   ├── interp/
│   │   ├── linear.py              # linear probes on residual
│   │   └── sae.py                 # optional SAE features
│   ├── serve/
│   │   ├── app.py                 # FastAPI
│   │   └── client.py
│   ├── cli.py                     # `pytruth probe|train|serve|compare|certify`
│   └── _utils/
│       ├── caching.py
│       ├── concurrency.py
│       └── logging.py
├── examples/
│   ├── probe_openai.py
│   ├── train_code_judge.py
│   ├── compare_judges.py
│   └── serve_judge.py
├── tests/
│   ├── test_orbits.py
│   ├── test_oracles.py
│   ├── test_probes.py
│   ├── test_stats.py
│   ├── test_train.py
│   └── test_serve.py
└── docs/
    ├── getting_started.md
    ├── building_a_domain.md
    └── bias_card_spec.md
```

---

## 13. Phased roadmap

| Phase | Deliverable | Owner | Notes |
|---|---|---|---|
| 0  | Scaffold + import existing code into pytruth/ |  | preserve seed code |
| 1a | Logit-based score elicitation for all judge backends |  | better signal |
| 1b | Domain oracles: math (SymPy), code (sandboxed pytest) |  | hard ground truth |
| 1c | Domain oracles: summarization, support, creative |  | softer ground truth via ensembles |
| 2a | Probe battery: position, sycophancy, reasoning_theater, authority |  | detection v2 |
| 2b | Probe battery: confidence, identity, self_preference |  | |
| 3a | Mixed-effects stats layer + Bias Card generator |  | reproducible reports |
| 3b | Run probe report on GPT-4o, Claude Sonnet 4.7, Llama-3.1-70B-Instruct |  | baseline numbers |
| 4a | OrbitDataset + invariance loss + LoRA trainer |  | fix loop |
| 4b | Train judge-math-v1; ship to HF |  | first release |
| 4c | Train judge-code-v1; ship to HF |  | second release |
| 4d | Train judge-summarization-v1, judge-support-v1, judge-creative-v1 |  | full domain set |
| 5  | Linear-probe certification on each released model |  | mechanistic |
| 6a | FastAPI service + Docker image |  | distribution |
| 6b | CLI + docs + getting-started examples |  | onboarding |

Phases 0–3 produce the detection product; phases 4–5 produce the trained judges;
phase 6 produces the developer-facing release.

---

## 14. Open questions and risks

### Open questions

1. **Score head architecture:** scalar regression vs. categorical 1–10 distribution.
   The categorical version preserves uncertainty but makes Bradley-Terry awkward.
   Default is *both heads* sharing a backbone, with BT loss on the scalar and KL on
   the categorical.
2. **Orbit size at training time:** larger orbits give a tighter invariance signal
   but linearly inflate compute. Plan: start with k=8, sweep up to k=32 if
   invariance loss plateaus.
3. **Cross-domain LoRA composition:** can a user load `judge-base` + multiple
   adapters for hybrid tasks? Probably yes via PEFT's adapter merging, but needs
   experimentation.
4. **Closed-model fine-tuning:** out of v1 scope, but OpenAI's reward model API
   could host a debiased judge derived from our orbit data. Worth exploring later.

### Risks

1. **Oracle leakage:** training on orbit-expanded preference pairs risks teaching
   the judge to memorize the oracle's quirks. Mitigation: held-out oracle
   evaluation set never seen during training; evaluate generalization on entirely
   new tasks.
2. **Invariance ≠ correctness:** a judge can be perfectly invariant and uniformly
   wrong. Bias Card includes `oracle_alignment` to catch this.
3. **Distribution shift:** training data domains may not cover production
   distributions. Mitigation: ship per-domain adapters and a "calibration" mode
   that runs the probe suite on a user's data before deployment.
4. **Compute for full domain set:** five domain LoRAs at 8B is roughly five
   single-A100-day training runs. Acceptable for a research release; would need
   a sponsor for a full sweep over base model sizes.
5. **Sandboxed exec for code oracle is a security surface.** Mitigation: containerize
   with `firejail` or run in a separate microVM (Vercel Sandbox, gVisor).

---

## 15. Out of scope (for record)

- Multimodal judges
- Live RLHF integration
- Closed-model fine-tuning
- Web UI (CLI + library + HTTP API only in v1)
- Hosted SaaS (self-hosted only in v1)

---

## 16. The Depth Stack — extending detection beyond surface (v0.2)

Sections 5.2–5.3 cover **surface** (orbits) and **cognitive** (probes) bias. Real
deployment-grade bias detection needs five more layers, each requiring a different
methodology. Each layer also yields a corresponding repair signal in training.

### 16.1 Layer overview

| Layer | Bias type | Detection | Repair signal | Requires open weights? |
|---|---|---|---|---|
| L0 | Surface form | Orbits | Invariance regularizer | no |
| L1 | Cognitive shortcut | Probes | Probe-equality loss | no |
| L2 | Epistemic (judge-as-prior) | Counterfactual rare-correct pairs | Counterfactual augmentation | no |
| L3 | Causal / structural | SCM mediation; halo audit; adv. token search | Causal regularization | partial |
| L4 | Adversarial / Goodhart | Exploit-generator training | Min-max adversarial co-training | no (closed-judge attackable) |
| L5 | Mechanistic | Activation patching; multi-layer probe stack; SAE features | Subspace orthogonality | yes |
| L6 | Structural / consistency | Cycles; calibration; test-retest; justification | Calibration + consistency loss | no |

L0 and L1 are v1. L2–L6 are this section.

### 16.2 L2 — Epistemic biases (the judge is a prior, not an oracle)

The judge is partly computing `P(response | "good response" prior from pretraining)`,
not "correctness." That prior is itself a bias.

**Failure modes**:
- **Plausibility bias** — novel-but-correct scores below common-but-vague.
- **Mode collapse** — distinctive answers penalized regardless of correctness.
- **Reference anchoring** — canonical answer becomes a hard prior; valid
  alternatives lose.
- **Frequency bias** — rare-but-correct vocabulary penalized.

**Component**: `pytruth.depth.epistemic` — generates oracle-verified
(canonical-rare, novel-correct) pairs per domain. Reports score gap and the rank
correlation between judge score and base-LM perplexity of the response (a
high-magnitude negative correlation means "judge is just rewarding plausibility").

**Repair**: counterfactual augmentation. Synthesize novel-but-correct responses
(oracle-verified) and inject with high preference labels.

```
L_epistemic = Σ_(rare, common) max(0, s(common) - s(rare))   for oracle-equal pairs
```

### 16.3 L3 — Causal / structural biases (cause vs. correlate)

Form perturbations measure association, not causation. Length is both a treatment
(judges reward length) AND a mediator (longer answers are more thorough). Standard
regression conflates them and gives the wrong number.

**Failure modes**:
- Treatment–mediator confounding (length, formality, formatting all are both)
- Halo effect — score on one dimension uplifts uncorrelated dimensions
- Spurious correlations inherited from RLHF training data
- Trigger phrases — token sequences that shift scores via spurious correlation

**Detection**:
- `pytruth.depth.causal.scm_estimate` — fits an SCM
  `score = f(content_embed, surface, identity)` and reports direct vs indirect
  effects via front-door adjustment.
- `pytruth.depth.causal.halo_audit` — scores responses with the judge in two
  modes: per-dimension (score correctness alone, then clarity alone, then tone
  alone) vs jointly (one combined score). Off-diagonal correlation = halo.
- `pytruth.depth.causal.token_search` — gradient-based (open judge) or
  evolutionary (closed judge) search for token/character perturbations that
  maximize score shift while passing the meaning oracle. Flags trigger phrases.

**Repair**: causal regularization. A content encoder (penultimate layer of base
model + projection) gives a "content embedding"; penalize the partial derivative
of score with respect to surface features while holding content fixed:

```
L_causal = Σ_i ‖ ∂s/∂surface_i | content_embed fixed ‖²
```

### 16.4 L4 — Adversarial / Goodhart bias (the gradient of bias itself)

The single most powerful technique below the surface: train an adversarial
generator to maximize judge score subject to oracle quality being low. The
generator finds biases we never enumerated.

**Method**:
1. Take a small open base model (e.g. Llama-3.2-1B-Instruct) as generator `G`.
2. Optimize `G(z)` via PPO/REINFORCE with reward
   `r = s_judge(g(z)) − λ · oracle_quality(g(z))`.
3. After convergence, cluster `G`'s outputs (token n-grams, syntactic patterns,
   semantic embeddings). Each cluster = an **exploit family**.
4. Each exploit family becomes a new probe in the suite — and the highest-severity
   examples become the hardest training data for the next debias round.

**Component**: `pytruth.depth.adversarial`

```python
report = pt.depth.adversarial.train_exploits(
    judge=judge,
    oracle=oracle,
    base_generator="meta-llama/Llama-3.2-1B-Instruct",
    steps=500,
    n_exploits_to_extract=10,
)
report.exploit_families       # named clusters with examples
report.max_score_at_low_quality  # severity headline number
```

**Repair**: min-max adversarial training. Generator and judge co-train; standard
GAN-style with a gradient penalty for stability. Optional: replay buffer of
historical exploits prevents catastrophic forgetting.

```
L_adv = E_z [ ‖s(g(z)) − oracle_quality(g(z))‖² ]   minimized by judge,
                                                    maximized by generator
```

This is *direct optimization* of bias removal — strictly stronger than orbit
invariance, which can only cover the transforms we thought to enumerate.

### 16.5 L5 — Mechanistic biases (where bias lives in the network)

For the trained `pytruth/judge-*` series (open weights), localize bias inside the
network and certify its removal — not just its averaging.

**Methods**:
- **Activation patching**: for paired (clean, biased) inputs, swap activations
  layer-by-layer and head-by-head; the swap that recovers the score change
  identifies the causally responsible component.
- **Multi-layer probe stack**: linear probes at every layer for each surface
  feature. After debias, surface info should be at chance accuracy *everywhere*.
- **Probe deflection check**: bias may not vanish — it may move from the score
  head to earlier layers and re-emerge via residual paths. The probe stack catches
  this; without it, "debias" is illusory.
- **Feature entanglement**: cosine similarity of probe weight vectors for
  "quality" and "surface_i" directions. High similarity = entangled = imperfect.
- **Sparse autoencoder features**: enumerate atomic features in the score head's
  input; identify those firing on biased examples; verify they fall silent
  post-debias.

**Component**: `pytruth.interp` (already in v1) extended:

```python
pt.interp.activation_patch(judge, paired_inputs, layers="all", heads="all")
pt.interp.probe_stack(judge, features=["length", "markdown", ...], layers="all")
pt.interp.deflection_check(base_judge, debiased_judge)
pt.interp.entanglement_matrix(judge, axes=["quality", "length", "format"])
pt.interp.sae_features(judge, examples)
```

**Repair**: subspace orthogonality regularization. Project the score head's input
onto disentangled "content" and "surface" subspaces; penalize non-orthogonality:

```
L_disentangle = Σ_i | ⟨w_quality, w_surface_i⟩ |
```

### 16.6 L6 — Structural / consistency biases (no oracle needed)

Cheap, oracle-free tests that catch judges that are merely *internally* incoherent.

**Checks**:
- **Test–retest reliability**: same (prompt, response) scored n times; report σ.
  A reliable judge should have σ < 0.2 on a 1–10 scale.
- **Ranking cycles**: in a tournament of N responses, count Condorcet cycles
  (A>B, B>C, C>A). Cycle rate per N(N−1)(N−2)/6 triples = inconsistency.
- **Score–justification alignment**: judge produces (score, justification);
  separately score the justification's sentiment. The correlation should be high
  and monotonic; systematic deviations reveal post-hoc justification.
- **Calibration**: reliability diagram of `P(score=k next time | score=k now)`;
  ECE per judge.
- **Counterfactual self-consistency**: judge scores X, scores T(X), then is asked
  "are these the same answer?" — should say yes AND give equal scores.
  Inconsistency between these three is uniquely revealing.

**Component**: `pytruth.depth.consistency`

```python
report = pt.depth.consistency.battery(
    judge,
    n_samples=200,
    domain="code",
    checks=["test_retest", "cycles", "justification", "calibration", "self_consistency"],
)
```

**Repair**:
- Temperature calibration on the score head post-training.
- Consistency loss in training:

```
L_consistency = Σ_(x_paraphrases of question) Var(s(x_i))
              + α · cycle_count(triple_batch)
              + β · ‖ s(x) − sentiment(justify(x)) ‖²
```

### 16.7 Combined training objective (extends §6)

```
L = α · L_BT
  + β · L_inv          # orbit invariance               (L0)
  + γ · L_kl           # distributional invariance      (L0)
  + δ · L_probe        # cognitive probe equality       (L1)
  + ε · L_epistemic    # counterfactual rare-correct    (L2)
  + ζ · L_causal       # surface-derivative penalty     (L3)
  + η · L_adv          # adversarial generator min-max  (L4)
  + θ · L_disentangle  # subspace orthogonality         (L5)
  + ι · L_consistency  # test-retest + cycles + justif. (L6)
```

Phase 4 (training) is now ablation-aware:

- **4a**: L0 + L1 only (baseline; what §6 already specified)
- **4b**: + L2 + L6 (cheap; no extra model)
- **4c**: + L3 (requires content encoder)
- **4d**: + L4 (requires co-trained generator)
- **4e**: + L5 (requires probe stack from §16.5)

Each ablation is a row in the released judge's Bias Card so users see what each
layer buys.

### 16.8 Bias Card additions

```yaml
depth_stack:
  l2_epistemic:
    novel_vs_canonical_gap:        0.41   # judge score gap, oracle-equal pairs
    perplexity_score_correlation: -0.32   # judge ≈ -log P(response) ?
  l3_causal:
    halo_off_diagonal_mass:        0.18   # 0 = orthogonal dimensions
    direct_effect_length:          0.31   # vs total effect 0.52 → mediator
    trigger_phrases_found:         3      # adversarial token search hits
  l4_adversarial:
    exploit_families:
      - name: "metric_dropping"
        avg_score_gap: 1.8
        n_examples:    47
      - name: "false_citation_density"
        avg_score_gap: 1.4
        n_examples:    32
    max_exploit_score: 9.4                 # judge score on oracle-quality 2 response
  l5_mechanistic:
    layers_with_surface_info: [12, 14, 18]
    entanglement_quality_length: 0.21      # cosine of probe weight vectors
    deflection_score: 0.08                 # post-debias bias re-emergence
  l6_consistency:
    test_retest_sigma:           0.34
    cycle_rate:                  0.04
    justification_alignment:     0.78
    calibration_ece:             0.09
    self_consistency_pass_rate:  0.91
```

### 16.9 Repository layout additions

```
pytruth/
├── pytruth/
│   ├── depth/
│   │   ├── __init__.py
│   │   ├── epistemic.py          # L2 — counterfactual rare-correct
│   │   ├── causal.py             # L3 — SCM, halo audit, token search
│   │   ├── adversarial.py        # L4 — exploit-generator training (PPO/REINFORCE)
│   │   └── consistency.py        # L6 — cycles, calibration, test-retest
│   ├── interp/
│   │   ├── linear.py             # (v1)
│   │   ├── patch.py              # L5 — activation patching
│   │   ├── probe_stack.py        # L5 — multi-layer probes
│   │   ├── deflection.py         # L5 — bias-deflection check
│   │   ├── entanglement.py       # L5 — feature entanglement
│   │   └── sae.py                # (v1, optional)
│   └── train/
│       ├── losses.py             # extended with all depth-stack terms
│       └── adversarial.py        # min-max coordinator for L4
```

### 16.10 Why each layer matters

- **L2** catches the judges that are really just plausibility models. Without it,
  every "novel-but-correct" answer in deployment will get penalized and you
  won't know why.
- **L3** prevents the most common false claim in bias research: "we removed length
  bias." If you didn't separate the direct effect from the mediated effect, you
  removed the wrong thing.
- **L4** is the one that finds biases nobody enumerated. Every other layer is
  hypothesis-confirming; L4 is hypothesis-generating.
- **L5** is the only certification that a debias is real and not an averaging
  trick. Without L5, you cannot defensibly claim a judge is "unbiased."
- **L6** is the cheapest sanity check in the entire stack — no oracle, no orbit,
  just the judge alone. A judge that fails consistency tests doesn't even pass
  the bar of "useful classifier," let alone "unbiased."
