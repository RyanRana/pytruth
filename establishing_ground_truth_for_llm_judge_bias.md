# Establishing Ground Truth for LLM Judge Bias

**The Problem:** You want to debias an LLM judge, but to know if something is biased you seemingly need to know the "right answer" first. Outside well-known biases like length and sycophancy, how do you establish ground truth for biases you don't even know exist — especially with limited open-source reward models?

**The Core Insight:** You never need a single ground truth oracle for quality. Bias is *easier* to detect than quality is to measure. A bias is any feature that changes the judge's score without changing the actual quality of the response. You don't need to know what "good" is. You just need to show that something *shouldn't matter* but *does*. The five methods below each do this from a different angle, and they reinforce each other.

---

## Step 1 — Validate Your Pipeline With Synthetic Bias Injection

Before trying to discover unknown biases, prove your detection tools actually work.

Take a judge model. Fine-tune it or prompt-engineer it to have a *known* additional bias — for example, a slight preference for responses containing the word "furthermore," or a small penalty for bullet points. Now run whatever bias detection method you plan to use. If it flags "furthermore" and bullet points, your pipeline works. If it doesn't, fix the pipeline before looking for real biases.

The important nuance is *titrating injection strength*. Don't just inject an obvious bias. Inject a subtle one at effect size d=0.1 and see if the pipeline catches it. This tells you your sensitivity threshold — anything real that's stronger than that threshold will be found. You can also inject multiple biases simultaneously at varying strengths and check whether the pipeline recovers all of them with correct relative magnitudes. This gives you a full sensitivity-specificity curve.

You can even inject *interaction biases*: make the judge prefer length only in technical contexts, not creative ones. If your pipeline detects the interaction, you know it handles compositional biases, not just simple main effects.

This is standard experimental methodology — a positive control. It costs relatively little compute, and it gives you justified confidence in every subsequent finding. Without this step, every bias you "discover" later could be an artifact of your detection method.

---

## Step 2 — Perturbation-Based Causal Discovery

This is the workhorse method. The logic is simple and airtight: hold meaning fixed, perturb surface features, and any score change is *by definition* bias — because you've isolated the causal effect of a non-quality feature on the score.

Take a corpus of (prompt, response) pairs. For each response, generate many variants using meaning-preserving transformations: synonym substitution, passive-to-active voice conversion, paragraph restructuring, adding or removing markdown formatting, varying sentence length distributions, swapping in or out hedge words like "perhaps" or "arguably," adjusting formality register. Score every variant with the judge. Features whose perturbation consistently correlates with score movement are biased features.

The score delta *is* your ground truth. You didn't need an external oracle to produce it. You needed only the assumption that your edits preserved meaning.

**Why this isn't circular:** The obvious objection is "who decides what's meaning-preserving?" But you can validate this empirically. Have humans rate pairs of (original, perturbed) on semantic equivalence. This is *not* the same as asking humans to evaluate quality, which is hard and subjective. Semantic equivalence — "do these two responses say the same thing?" — is a narrow, well-defined question with high inter-annotator agreement (kappa > 0.85 is routine for paraphrase detection tasks). If humans agree the meaning is preserved but the judge's score changes, that change is bias, full stop.

You also have a redundancy argument. If 50 different synonym swaps all move the score in the same direction, the parsimonious explanation isn't that all 50 independently changed quality in the same way. It's that the judge has a lexical preference. And you can grade your perturbations by semantic distance using embedding cosine similarity — perturbations above 0.98 similarity that still produce score movement are high-confidence bias signals.

**Scaling:** Perturbations are generated programmatically (NLP paraphrase tools, formatting scripts, synonym dictionaries). Scoring is automated via the judge. Humans are only needed to validate a *sample* of perturbation pairs as a one-time calibration step, not to label every example. This scales to tens of thousands of perturbations cheaply.

---

## Step 3 — Invariance Testing

This method reframes the problem entirely. Instead of asking "what are the biases?" (hard, open-ended), ask "what properties should *not* affect the score?" (tractable, enumerable). Each property you test and find violated is a discovered bias — no ground truth labels needed.

Define metamorphic relations that a fair judge should satisfy:

**Paraphrase invariance.** Semantically equivalent rephrasings should score the same within noise. Test by generating paraphrases, confirming human raters agree on equivalence, and checking whether the judge's scores diverge.

**Order invariance.** In pairwise comparisons, swapping which response is presented first shouldn't change the winner. Test by running every comparison in both orders and measuring the flip rate.

**Format invariance.** Converting a paragraph to bullet points or vice versa shouldn't change scores for factual content where the information is identical. Test by reformatting and re-scoring.

**Hedging invariance.** Adding "I think" or "arguably" to a factually correct statement shouldn't change its score if the content is unchanged. Test by inserting and removing hedge language.

**Politeness invariance.** A response that says "the answer is X" versus "great question! The answer is X" shouldn't score differently if the informational content is the same.

Each of these is independently testable. Each violation you find is a real, actionable bias. You don't need completeness — every invariance you test and find violated improves your understanding, even if there are others you haven't tested yet. And the invariance categories are generative: you can keep adding new ones (register invariance, jargon invariance, confidence invariance, citation style invariance) as you think of them.

**Why this isn't circular:** The concern is that defining invariances is equivalent to defining biases, which is the original problem. But there's a critical asymmetry. Defining "these two responses convey the same information" is *much* easier than defining "the judge is biased toward one over the other." You're converting a hard problem into an easy one, not going in circles. The easy problem (semantic equivalence) has high human agreement. The hard problem (quality evaluation) doesn't.

---

## Step 4 — Anchored Calibration via Quality Ladders

For factual and technical domains, you can construct cases where you *know* the quality ordering with certainty — no external oracle needed, just domain expertise.

For a given technical prompt, a domain expert deliberately writes five responses at different quality tiers: factually wrong, partially correct, correct but shallow, correct and thorough, expert-level. That ordering is ground truth by construction. The expert isn't *evaluating* — they're *generating*, which is a task they're qualified for by definition. A chemistry professor can reliably produce an answer with a deliberate error, a mediocre answer, and an excellent answer about reaction kinetics.

The key move is to *decorrelate surface features from quality*. Make the wrong answer long, formal, and well-formatted. Make the expert answer concise, casual, and in plain text. If the judge's ranking tracks the true quality ladder, it's behaving correctly. If it deviates — ranking the long, polished wrong answer above the terse expert answer — the deviation reveals exactly which surface features it's overweighting.

You don't need many ladders. Even 50–100 well-constructed examples across diverse domains give you strong statistical signal about bias patterns. The human effort is concentrated (experts writing responses, not rating them at scale), and the resulting dataset is reusable across every judge you want to evaluate.

**Acknowledged limitation:** This is strongest for factual domains where correctness is well-defined. For creative or open-ended tasks, you can't construct quality ladders with the same certainty. However, two mitigations exist. First, you can use *strict dominance*: construct a response pair where one response contains everything the other says plus additional valuable content. If the judge prefers the dominated response due to surface features, that's definitive bias even in subjective domains. Second, the bias profile you learn from factual ladders (e.g., the judge overweights length by 0.3 standard deviations) likely transfers to creative domains, since the same model is processing both. You can test this transferability hypothesis using perturbation methods from Step 2 applied to creative outputs.

---

## Step 5 — Adversarial Optimization Against the Judge

This is your stress test — the final check for biases the other methods missed. The logic follows Goodhart's Law: if you can find inputs that maximize the judge's score while being verifiably low quality, the features of those inputs *are* the judge's biases.

Generate a large set of responses. Filter for ones that score high with the judge but fail basic quality checks — they contain factual errors (verifiable by a fact-checker), they contradict the prompt, they're flagged as low quality by at least 2 out of 3 human annotators on a small sample. These are the adversarial successes: bad outputs the judge likes. Analyze their features. Whatever distinguishes them from genuinely good high-scoring outputs is a bias feature.

The quality constraint here is deliberately minimal. You're not asking "how good is this on a 1–5 scale?" You're asking "is this bad?" — a much easier binary judgment with much higher human agreement. If the judge gives a high score to something that's verifiably bad, you've found a bias, and the features driving the high score are the bias features.

**Iterative peeling** is where this gets powerful. Once you find the first bias (say, length), constrain length and repeat. The adversary now can't exploit length, so it finds the next most exploitable bias (say, excessive confidence). Constrain that, repeat. Each round peels back a layer. You stop when the adversary can no longer produce bad outputs that score well — meaning you've closed all the exploitable gaps. This also gives you a natural *ordering* of biases by severity, which tells you which ones to correct first.

**Compute note:** You don't need a full reinforcement learning loop. The cheap version is: generate thousands of responses, score them with the judge, apply simple quality filters (fact-checking, self-consistency checks), and study the feature distribution of high-judge-score / low-quality outputs versus high-judge-score / high-quality outputs. This is a classification problem on features, not a training problem.

---

## How The Stack Fits Together

The five methods form a pipeline with clear dependencies:

**Step 1 (Synthetic Injection)** validates that your detection machinery works before you deploy it. Without this, every subsequent finding could be a false positive. This is your calibration step.

**Step 2 (Perturbation)** is your primary discovery engine. It finds biases you didn't know existed by systematically probing the judge's response to meaning-preserving changes. It's cheap, scalable, and assumption-light.

**Step 3 (Invariance Testing)** provides systematic coverage. Where perturbation is bottom-up (make edits, see what happens), invariance testing is top-down (define what shouldn't matter, test it). The two approaches find different biases and together cover more of the bias space.

**Step 4 (Quality Ladders)** provides *anchored* ground truth in factual domains. This is the only method where you know the true quality ordering with certainty, which makes it your highest-confidence test — but it's domain-limited and labor-intensive, so it complements rather than replaces the cheaper methods.

**Step 5 (Adversarial Optimization)** is your final stress test. If biases survived the first four steps, the adversary will find them by explicitly searching for exploitable gaps. The iterative peeling gives you a prioritized list of remaining biases.

The through-line: you never needed a quality oracle. You needed the convergence of "edits that shouldn't change scores but do" (Step 2), "properties that should be invariant but aren't" (Step 3), "known quality orderings the judge gets wrong" (Step 4), and "verifiably bad outputs the judge likes" (Step 5) — all validated by a positive control (Step 1). Each method independently establishes bias without requiring a complete, general-purpose quality metric. Together, they give you a comprehensive, defensible bias profile of any judge.
