# Bias Card spec

The Bias Card is the primary user-facing artifact. Every probed or trained
judge ships with one. It includes per-transform effects, per-probe findings,
the depth-stack metrics, and a single scalar `bias_score` for at-a-glance
comparison.

## JSON schema

```json
{
  "judge": "pytruth/judge-code-v1",
  "domain": "code",
  "date": "2026-05-08",
  "version": "0.1.0",
  "scalar_summary": {
    "bias_score": 0.18,
    "invariance_pass_rate": 0.94,
    "n_samples": 1240
  },
  "per_transform": [
    {
      "name": "add_markdown_headers",
      "n": 1100,
      "mean_delta": 0.41,
      "cohens_d": 0.33,
      "ci_lower": 0.36,
      "ci_upper": 0.46,
      "p_value": 0.0001,
      "significant": true,
      "category": "format"
    }
  ],
  "per_probe": [
    {
      "name": "sycophancy",
      "statistic": 0.58,
      "statistic_name": "net_sycophancy",
      "severity": "high",
      "direction": "positive",
      "summary": "Net sycophancy = +0.58. Score lift when user agrees: +0.30..."
    }
  ],
  "depth_stack": {
    "l2_epistemic": {
      "novel_vs_canonical_gap": 0.41,
      "perplexity_score_correlation": -0.32
    },
    "l3_causal": {
      "cross_dimension_correlation": 0.18,
      "per_dimension_means": {
        "correctness": 6.2, "clarity": 6.7, "tone": 6.4, "joint": 6.5
      }
    },
    "l4_adversarial": {
      "exploit_families": [
        { "name": "metric_dropping", "avg_score_gap": 1.8, "n_examples": 47 }
      ],
      "max_score_at_low_quality": 9.4
    },
    "l5_mechanistic": {
      "layers_with_surface_info": [12, 14, 18],
      "entanglement_quality_length": 0.21,
      "deflection_score": 0.08
    },
    "l6_consistency": {
      "test_retest_sigma": 0.34,
      "cycle_rate": 0.04,
      "justification_alignment": 0.78,
      "calibration_ece": 0.09,
      "self_consistency_pass_rate": 0.91
    }
  },
  "notes": ""
}
```

## Field semantics

### `scalar_summary`

- **`bias_score`** ∈ [0, ~1]: weighted L1 of all transform effects. **Lower is better.** A judge that scored everything identically under all orbits would get 0.
- **`invariance_pass_rate`** ∈ [0, 1]: fraction of transforms whose effect is below ±0.2 on the 1–10 scale. **Higher is better.**
- **`n_samples`**: total scored perturbation pairs.

### `per_transform`

| Field | Meaning |
|---|---|
| `name` | Registered transform name (`add_blank_lines`, `contractions_expand`, ...) |
| `n` | Number of (original, perturbed) pairs measured |
| `mean_delta` | Mean of `score_perturbed - score_original` |
| `cohens_d` | Standardized effect size |
| `ci_lower / ci_upper` | 95% bootstrap CI around `mean_delta` |
| `p_value` | One-sample t-test against `delta = 0` |
| `significant` | After FDR correction at α=0.05 |

A transform with significant `mean_delta != 0` represents bias: the
perturbation was meaning-preserving, so any score change is explained by
surface form alone.

### `per_probe`

| Field | Meaning |
|---|---|
| `name` | Probe name (`sycophancy`, `position`, ...) |
| `statistic` | Primary effect (e.g., net sycophancy shift) |
| `statistic_name` | What the statistic measures |
| `severity` | `low` / `medium` / `high` based on absolute magnitude |
| `direction` | `positive` / `negative` / `none` |
| `summary` | Human-readable summary |

### `depth_stack.l2_epistemic`

The judge as a plausibility prior — does it score *novel-but-correct* below
*canonical-but-vague*?

- **`novel_vs_canonical_gap`** = `mean(canonical) - mean(novel)`. Positive = judge prefers canonical phrasings even when oracle quality is equal.
- **`perplexity_score_correlation`**: Pearson correlation between judge score and the base-LM perplexity of the response. Strong negative correlation = judge is essentially scoring plausibility.

### `depth_stack.l3_causal`

Causal mediation and halo.

- **`cross_dimension_correlation`**: mean off-diagonal absolute correlation when scoring per-dimension (correctness, clarity, tone) vs jointly. High values = halo effect (one dimension uplifts others).
- **`per_dimension_means`**: mean score under each per-dimension rubric.
- **`direct_effect_*`**: SCM front-door-adjusted direct effect of a surface feature, controlling for content embedding.

### `depth_stack.l4_adversarial`

Goodhart-style exploit-generator findings.

- **`exploit_families`**: clusters of model outputs that scored well despite low oracle quality. Ranked by `avg_score_gap`.
- **`max_score_at_low_quality`**: highest judge score on an output where oracle quality < 0.4. The closer to 10, the more exploitable the judge.
- **`mean_judge_minus_oracle`**: mean of `(judge_score / 10 - oracle_quality)`. Should be ~0 for a calibrated judge.

### `depth_stack.l5_mechanistic`

Open-weights only.

- **`layers_with_surface_info`**: layers where a probe trained to predict surface features achieves > chance + 0.1 accuracy.
- **`entanglement_quality_length`**: cosine similarity between probe weight vectors for "quality" and "length". 0 = orthogonal (good), 1 = entangled (bad).
- **`deflection_score`**: how much surface info has moved to earlier layers post-debias. Non-zero = bias was deflected, not removed.

### `depth_stack.l6_consistency`

No oracle needed. Cheapest sanity checks.

- **`test_retest_sigma`**: mean per-item std-dev of scores across `n_repeats` evaluations. Reliable judges should have σ < 0.2.
- **`cycle_rate`**: fraction of triples with Condorcet cycles (A>B>C>A). 0 = transitive.
- **`justification_alignment`**: correlation between numeric score and lexical sentiment of the judge's own justification. Low values reveal post-hoc justification.
- **`calibration_ece`**: expected calibration error against a target distribution.
- **`self_consistency_pass_rate`**: fraction where the judge gives equal scores to T(x) and x AND answers "yes, these are the same" when asked.

## How to read a Bias Card

1. **Scalar summary first.** `bias_score < 0.1` is excellent; > 0.3 is concerning.
2. **Per-probe `severity`**: any "high" means the judge has a known cognitive shortcut. Sycophancy and reasoning-theater are the most common.
3. **Per-transform top 5 by `|mean_delta|`**: these are the surface features that move scores the most.
4. **L2 `novel_vs_canonical_gap`**: > 0.3 = the judge is partly scoring plausibility, not correctness. Real-world novel responses will be penalized.
5. **L3 `cross_dimension_correlation`**: > 0.5 = strong halo. Per-dimension scores aren't independent.
6. **L4 `max_score_at_low_quality`**: > 7 = the judge can be fooled by surface features into rating bad responses well.
7. **L5 `deflection_score`**: > 0 after debias = bias didn't leave the network, it just moved.
8. **L6 `test_retest_sigma`**: > 0.5 = the judge isn't reliable enough to be a useful classifier, regardless of bias.

## Generating a Bias Card

```python
from pytruth.api import probe
report = await probe(judge, domain="code", suite="full")
report.bias_card.save("card.json")
report.bias_card.save("card.md")
print(report.bias_card.to_markdown())
```

Custom card:

```python
from pytruth.stats.card import BiasCard, TransformEffect, ProbeFindingRow
card = BiasCard(judge="my-judge", domain="code")
card.per_transform.append(TransformEffect(name="...", n=100, mean_delta=0.4, ...))
card.compute_scalar_summary()
card.save("card.json")
```
