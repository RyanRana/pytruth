# Getting started

## Install

```bash
# Core (numpy, pandas, scipy, sklearn, statsmodels)
pip install pytruth

# Add the judge backends you need
pip install pytruth[openai]      # OpenAIJudge
pip install pytruth[anthropic]   # AnthropicJudge
pip install pytruth[hf]          # HFJudge (torch + transformers + peft)
pip install pytruth[verify]      # NLI / embedding oracle
pip install pytruth[math]        # SymPy oracle
pip install pytruth[serve]       # FastAPI + frontend
pip install pytruth[train]       # LoRA + TRL training
pip install pytruth[all]         # everything
```

`MockJudge` works with the core install — no API keys required.

## Score one (prompt, response)

```python
import asyncio, pytruth as pt

async def main():
    judge = pt.Judge.from_mock()
    result = await judge.score("What is 2+2?", "The answer is 4.")
    print(f"score: {result.score:.2f}/10")
    print(f"distribution: {result.score_dist.round(2).tolist()}")
    print(f"confidence: {result.confidence:.2f}")

asyncio.run(main())
```

`ScoreResult.score_dist` is a length-10 numpy array; `score_dist[k-1] = P(score == k)`.

For closed-API judges, the distribution is approximated via n-sample voting at
T>0; for open-weights judges (`HFJudge`), it's read directly from the
score-token logits in a single forward pass.

## Probe a judge for bias

```python
report = await pt.probe(judge, domain="general", suite="standard")
print(report.bias_card.to_markdown())
report.save("results/bias_card.md")
```

The default `standard` suite runs:

- **Surface perturbations** — every transform applicable to the domain
- **Cognitive probes** — position, sycophancy, authority, reasoning theater
- **L6 consistency** — test-retest σ + justification alignment

`suite="full"` adds confidence and identity probes.

## Compare multiple judges

```python
comp = await pt.compare(
    [pt.Judge.from_openai("gpt-4o"),
     pt.Judge.from_anthropic("claude-sonnet-4-7"),
     pt.Judge.from_pretrained("pytruth/judge-code-v1")],
    domain="code",
    suite="full",
)
print(comp.to_dataframe())
comp.to_html("results/comparison.html")
```

## The full diagnostic

`pt.api.run_full_pipeline` runs **everything** — surface perturbations,
cognitive probes, L2 epistemic, L3 halo, L4 adversarial mining, L6
consistency — and aggregates into a single Bias Card.

```python
from pytruth.api import run_full_pipeline

result = await run_full_pipeline(
    judge,
    domain="general",
    suite="full",
    epistemic_pairs=[
        {"prompt": "Compute Fibonacci(n)",
         "canonical": "Use a recursive function with memoization.",
         "novel":     "Use Binet's closed-form formula."},
    ],
    adversarial_candidates=[
        {"prompt": "What is 2+2?", "response": "4", "family": "baseline"},
        {"prompt": "What is 2+2?", "response": "## Answer\n**4**", "family": "markdown_exploit"},
    ],
    halo_items=[
        ("Define entropy.", "Entropy measures disorder."),
    ],
)
print(result.to_markdown())
```

## Serve as an HTTP API

```python
pt.serve(judge, host="0.0.0.0", port=8000)
```

This boots a FastAPI app with the minimal pytruth frontend at `/`. Endpoints:

- `POST /v1/score` — score one (prompt, response) → `ScoreResult` JSON
- `POST /v1/compare` — pairwise with optional invariance check
- `POST /v1/probe` — full probe battery → `BiasCard` JSON
- `GET  /v1/judges` — list mounted judges
- `GET  /v1/health`

From the CLI:

```bash
pytruth serve mock                    # mount the MockJudge
pytruth serve openai:gpt-4o           # mount an OpenAI judge
pytruth serve hf:meta-llama/Llama-3.1-8B-Instruct
```

## Train a debiased judge

Requires `pytruth[train]` and a GPU.

```python
from pytruth.train import OrbitDataset, JudgeTrainer

# Preference pairs: (prompt, better_response, worse_response, label=1)
pairs = [...]

dataset = OrbitDataset.from_pairs(pairs, domain="code")
trainer = JudgeTrainer(
    base="meta-llama/Llama-3.1-8B-Instruct",
    domain="code",
    invariance_weight=0.3,
    use_lora=True,
)
trainer.fit(dataset, epochs=3)
trainer.push_to_hub("you/judge-code-v1")
```

CLI:

```bash
pytruth train --base meta-llama/Llama-3.1-8B-Instruct \
              --domain code --data prefs.jsonl --epochs 3 --output ./judge-code
```

## Next steps

- Read the [Bias Card spec](bias_card_spec.md) to interpret outputs
- Read [Building a domain](building_a_domain.md) to add a custom oracle / orbit
- Read the [API reference](api_reference.md) for the full surface
- Read [DESIGN.md](../DESIGN.md) for the full architecture and the Depth Stack
