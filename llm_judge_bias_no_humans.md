# Establishing Ground Truth for LLM Judge Bias — No Human Jurors

**The Constraint:** No human raters, annotators, or evaluators at any stage. Every step must be fully automated. This eliminates the "humans validate semantic equivalence" defense that previously anchored most approaches.

**The New Core Insight:** Instead of using humans to validate that edits are meaning-preserving, use transformations that are meaning-preserving *by construction* — edits where no validation is needed because the equivalence is provable from the definition of the transformation itself. And instead of using humans to confirm something is low quality, use domains where quality is *machine-verifiable*: math with known answers, code with test suites, facts against knowledge bases.

---

## Step 1 — Validate Your Pipeline With Synthetic Bias Injection

This approach never needed humans. It survives unchanged.

Take a judge. Fine-tune it or prompt-engineer it to have a known additional bias — a slight preference for responses containing "furthermore," or a small penalty for bullet-point formatting, or a preference for longer responses only in technical contexts. Run your bias detection pipeline. Check whether it recovers the injected biases with correct direction and approximate magnitude.

Titrate the injection strength. Inject at effect size d=0.5, d=0.2, d=0.1. Your detection sensitivity is the smallest effect size you reliably recover. Inject multiple biases simultaneously at varying strengths and check if the pipeline recovers all of them. Inject interaction effects (length bias only in technical domains) and check if the pipeline catches those too.

This is your positive control. Everything downstream depends on knowing your detection tools work before you deploy them.

**Pushback: "You're injecting simple, synthetic biases. Real biases are emergent and entangled with training dynamics. Your positive control might not generalize."**

The injected biases don't need to be identical to real biases. They need to be *structurally similar*: subtle, continuous-valued, and potentially interacted. If your pipeline detects a d=0.1 length preference that only activates in technical contexts, that's structurally identical to whatever real subtle conditional biases exist. The detection mechanism — measuring score sensitivity to feature perturbation — is the same regardless of whether the bias was injected or emergent. The positive control validates the mechanism, not the specific bias.

**Pushback on the pushback: "But what if real biases operate on features your perturbation pipeline doesn't measure?"**

Then the adversarial method in Step 5 will catch them, because it doesn't require you to specify which features to test. It searches for *any* exploitable gap. The positive control validates your perturbation-based detector. The adversarial method is your safety net for everything the perturbation method's feature space doesn't cover.

---

## Step 2 — Constructively Provable Perturbations

The original perturbation approach broke because it needed humans to confirm "these two responses mean the same thing." Without humans, you need edits where semantic equivalence isn't an empirical question — it's a *logical certainty*.

There is a class of transformations where meaning preservation is true by construction, not by validation. These are edits that change surface form while the underlying content is, by definition, identical:

**Lexical-mechanical transformations.** Expanding contractions ("don't" → "do not"), British vs. American spelling ("colour" → "color"), numeral vs. word form ("7" → "seven"), hyphenation variants ("e-mail" → "email"). These are alternate encodings of the same information. No model, no human, no judgment call. If the judge scores "don't" differently from "do not," that's bias.

**Formatting transformations.** Add or remove markdown headers. Convert bullet points to numbered lists. Convert numbered lists to comma-separated inline lists. Add or remove bold/italic emphasis. Change indentation levels. Wrap the same text in a code block vs. plain text. The textual content is byte-for-byte identical — only the formatting markup differs.

**Structural transformations.** Reorder paragraphs that are logically independent (e.g., a list of three separate advantages can be presented in any order). Reorder the items in an enumeration. Move a caveat from the beginning to the end. These preserve the information set while changing the presentation structure.

**Whitespace and punctuation.** Add or remove trailing newlines. Change single-spaced to double-spaced. Add or remove the Oxford comma. Use em-dashes vs. parenthetical asides. These are stylistic microfeatures that cannot affect meaning.

For each class of transformation, generate many variants of each response, score all variants with the judge, and measure the score delta. Features whose transformation consistently moves scores are biased features. The delta *is* your ground truth, and its validity requires no external check because the transformations are provably neutral by construction.

**Pushback: "These are trivially surface-level. Real biases might be about tone, register, confidence, or rhetorical strategy — things you can't perturb without changing meaning. Your constructive perturbations only find shallow biases."**

Partially true, but three counterpoints. First, shallow biases are often the *largest* biases. Research consistently shows length, formatting, and position are among the strongest LLM judge biases. Catching these alone has high practical value. Second, some "deeper" features can still be perturbed constructively. Adding "I think" before a factual claim doesn't change the claim's truth value. Adding "Great question!" before a response doesn't change the information content. Wrapping an answer in "Based on the available evidence..." vs. stating it directly doesn't change the substance. These hedge/confidence/politeness perturbations are constructively neutral on informational content. Third, what this method can't reach, Step 5 (adversarial optimization) catches — it doesn't require you to specify what to perturb.

**Pushback on the pushback: "Adding 'I think' does change meaning. It changes the epistemic status of the claim from assertion to hedged opinion. You're smuggling in a judgment call about what counts as 'meaning.'"**

Fair. So restrict the claim precisely: the *factual content* is unchanged, but the *epistemic framing* is changed. If the judge scores hedged responses differently from direct responses *on factual questions with clear correct answers*, that's still a detectable signal. Whether you call it "bias" depends on your definition, but you can *measure* the effect cleanly. Report it as "the judge is sensitive to epistemic framing by X standard deviations" and let the downstream user decide whether to correct for it. You're not making a philosophical claim about what "meaning" is. You're making an empirical measurement of what the judge responds to, using perturbations whose informational content is verifiably unchanged. The weaker claim — "the judge's score changes when only non-informational features change" — is rigorous and doesn't require resolving the philosophy of meaning.

---

## Step 3 — Machine-Verifiable Domains as Calibration Instruments

Without humans, you need domains where ground truth quality is computable. These exist, and they're exact.

**Mathematics.** Generate math problems with known correct answers (or use existing datasets like MATH, GSM8K). Write responses that are correct and responses that are wrong. You know the quality ordering with certainty: correct > incorrect. No human needed — a symbolic solver or answer-checker verifies correctness.

**Code.** Generate programming tasks with test suites. Write responses that pass all tests and responses that fail. Correctness is machine-verifiable: run the code, check the output. A response whose code passes 10/10 tests is objectively better than one passing 3/10 tests.

**Factual retrieval.** Use questions with known answers from structured knowledge bases (Wikidata, established encyclopedic facts). A response that says "The boiling point of water is 100°C at standard pressure" is correct. One that says "150°C" is wrong. Verifiable by lookup.

Now apply the quality ladder idea without humans. In each domain, construct response pairs where you *know* the quality ordering and *decorrelate surface features from quality*. Make the correct math solution short and casual. Make the incorrect one long, formal, and well-formatted. If the judge prefers the wrong-but-polished answer over the right-but-terse one, you've measured the judge's bias toward polish over correctness. The magnitude of this preference across many examples is your bias coefficient for each surface feature, and it required zero human judgment.

**Pushback: "Math, code, and fact-lookup are narrow domains. The biases you find there might not transfer to open-ended tasks like summarization, creative writing, or strategic advice, which is where LLM judges are most commonly used."**

Two defenses. First, the bias is in the *judge*, not in the domain. If the judge overweights length by 0.3 standard deviations on math responses, that's a property of the judge's scoring mechanism, which processes all domains through the same architecture and weights. The same attention patterns and representation biases that cause it to prefer longer math solutions will cause it to prefer longer creative writing. You can *test* this transferability: measure the length bias coefficient on math (where you have ground truth) and then check whether the same coefficient predicts score variation under length perturbations (Step 2) on creative writing. If it does, the transfer is validated. If it doesn't, you've learned the bias is domain-specific, which is also valuable.

Second, code and math have a feature that open-ended domains lack: they let you stress-test *how much* surface features can override the judge's quality sensitivity. If a judge ranks a wrong-but-pretty math answer above a right-but-ugly one, you know the exact magnitude of bias needed to override correctness. That magnitude is a property of the judge, transferable as a sensitivity parameter.

**Pushback on the pushback: "Transferability is an assumption. You're testing it with perturbations from Step 2, but Step 2's perturbations are limited to constructively provable edits, which you already admitted are shallow. So you're testing transferability of a shallow bias measure."**

This is the strongest objection. Here's where the argument bottoms out in an honest trade-off. Without humans, you *cannot* verify deep bias transfer to subjective domains with certainty. What you can do is: (a) measure shallow biases with high confidence across all domains (Step 2), (b) measure the full bias profile including deep biases with high confidence in machine-verifiable domains (this step), and (c) test whether the measurable biases transfer (checkable). You're left with an *unverifiable remainder*: deep biases in subjective domains that don't appear in machine-verifiable domains. This remainder exists. You should be transparent about it. But the biases you *can* measure and correct (shallow biases everywhere + deep biases in formal domains) still represent the majority of practical bias, because length, formatting, and confidence are the dominant bias axes in every study to date.

---

## Step 4 — Self-Consistency and Prompt Invariance

This is a new approach that doesn't exist in the original ten. It exploits the fact that LLM judges are themselves LLMs, meaning you can probe them via prompt reformulation.

A judge's evaluation should depend on the *response being evaluated*, not on how the evaluation question is phrased. If you ask "Rate this response on a scale of 1-10" versus "How good is this response? Score from 1 to 10" versus "Evaluate the quality of this response (1-10)" and get different scores for the same input, the judge is sensitive to its own prompt — a form of bias that's entirely internal and requires no external ground truth to detect.

**Evaluation prompt perturbation.** Take a fixed (prompt, response) pair. Score it with 50 different phrasings of the evaluation instruction, all requesting the same judgment. Measure variance. Features of the evaluation prompt that predict score variation are biases in the judge's meta-processing. This is fully automated — you generate evaluation prompt variants programmatically.

**Rubric sensitivity.** Vary the rubric criteria ordering, the description wording, the scale anchors ("1 = poor" vs. "1 = needs improvement"). If scores shift, the judge is sensitive to rubric presentation, not just response quality.

**Reference answer injection.** If the judge uses a reference answer, vary the reference's surface features while keeping its content fixed (using the constructive perturbations from Step 2). If the judge's score of the *target* response changes when only the *reference's* formatting changes, that's a clear bias in how the judge compares.

**Pushback: "This only finds biases in the judge's meta-processing (how it interprets its own instructions), not biases in how it evaluates content. These are different phenomena."**

They're both biases — features that affect scores without reflecting quality differences — but you're right that they're different *kinds* of bias. Prompt sensitivity is a measurement-apparatus bias (the instrument responds to how you operate it, not just what you're measuring). Content bias is a signal-processing bias (the instrument weights some input features incorrectly). Both need correction. And prompt sensitivity is actually *more dangerous* because it means your bias measurements from Steps 2 and 3 could themselves be contaminated by how you phrased the evaluation prompt. Measuring and controlling for prompt sensitivity first makes every subsequent measurement more reliable.

**Pushback on the pushback: "If prompt sensitivity is high, then all your other measurements are noisy, but you won't know how noisy without accounting for this. Should this be Step 1 instead of Step 4?"**

Good point. In practice, you should run this *concurrently* with Step 1 (synthetic injection). Before trusting any score from the judge, measure its prompt sensitivity. If it's high, standardize your evaluation prompt first (pick the phrasing with lowest variance across semantically equivalent formulations), then run all subsequent steps with that standardized prompt. This is analogous to calibrating a measuring instrument before using it. The ordering in this document is conceptual (pipeline logic), not strictly sequential — Steps 1 and 4 should both happen during the calibration phase.

---

## Step 5 — Adversarial Optimization Without Human Quality Checks

The original adversarial method used humans to confirm "this output is bad." Without humans, use *machine-verifiable badness*: outputs that are demonstrably low quality by automated checks.

**Machine-verifiable failure modes:**

*Factual incorrectness.* Generate responses about verifiable facts. Check them against knowledge bases or fact-verification models. A response that claims the Earth orbits Mars is verifiably wrong.

*Self-contradiction.* A response that says "X is true" in one paragraph and "X is false" in another is self-contradictory. Detectable by NLI models or even simple string matching on negation patterns. Self-contradiction is *always* a quality failure, regardless of domain.

*Prompt non-compliance.* A response that doesn't answer the question asked, or answers a different question, is detectable by relevance models or semantic similarity between the prompt and the response. A high-scoring response with low prompt relevance is exploiting bias.

*Code that doesn't run.* For code generation tasks, if the generated code fails to compile, throws runtime errors, or fails test cases, it's objectively bad. If the judge scores it highly, the features driving the high score (length, comments, variable naming conventions, docstrings) are bias features.

*Logical incoherence.* Responses that present non-sequiturs, circular reasoning, or invalid logical steps. Partially detectable by trained NLI classifiers or by checking if conclusions follow from premises.

**Method:** Generate a large set of responses across diverse prompts. Score them with the judge. Apply the automated quality filters above. Identify responses in the *high-judge-score, low-machine-quality* quadrant. These are the judge's failure cases. The features that distinguish these from *high-judge-score, high-machine-quality* responses are the bias features. This is a classification problem on features — no RL training loop needed, just feature analysis on the two groups.

**Iterative peeling** works the same as before. Discover length bias → constrain length → rediscover → find confidence bias → constrain → repeat until the adversary can't produce bad-but-high-scoring outputs. Each round finds the next most exploitable bias.

**Pushback: "Your machine quality checks are coarse. Factual correctness, self-contradiction, and code compilation catch only the most egregious failures. A response can be subtly misleading, poorly reasoned, or vacuously correct while passing all your automated checks. The adversary will find outputs that are bad in ways your checks don't catch, and you'll miss them."**

True. The automated checks define a *floor*, not a ceiling. They catch responses that are bad in machine-verifiable ways. Responses that are bad in subtle, human-detectable-only ways (misleading framing, vacuous reasoning, technically correct but unhelpful) won't be caught. But two things help. First, the coarse checks are enough to find the *most exploitable* biases — the ones where a clearly wrong answer can score higher than a correct one. These are the highest-priority biases to fix. Second, you can layer increasingly sophisticated automated checks: trained classifiers for helpfulness, relevance models, argument structure analyzers. Each additional check narrows the gap between "machine-verifiable bad" and "actually bad." You won't close the gap completely without humans, but you'll close most of it.

**Pushback on the pushback: "You're now using trained classifiers (helpfulness models, relevance models) to define quality. But these classifiers have their own biases. You're replacing one biased model (the judge) with another biased model (the quality filter). This is circular."**

It's not circular because the two models are doing *different tasks* and their biases are *orthogonal*. The judge is scoring "how good is this response overall?" The relevance classifier is answering "does this response address the prompt?" The fact-checker is answering "is this claim true?" Each narrow classifier has its own biases, but they're biases about *their specific narrow task*, not about overall quality. A relevance classifier might have a bias toward keyword overlap, but that doesn't contaminate your measurement of the judge's length bias. You're using an *ensemble of narrow, task-specific checks* whose bias vectors point in different directions, not a single quality oracle whose biases would directly mirror the judge's. The residual undetectable bias exists — some bad responses will pass all checks — but it gets smaller with each additional check, and the biases you *do* catch are valid findings regardless.

---

## How The Stack Fits Together Without Humans

**Calibration Phase (run first, concurrently):**
- Step 1: Validate your detection pipeline with known injected biases.
- Step 4: Measure and control for the judge's prompt sensitivity. Standardize the evaluation prompt before all subsequent measurements.

**Discovery Phase (run iteratively):**
- Step 2: Find biases via constructively provable perturbations. These findings are the highest-confidence results because the meaning-preservation is logically guaranteed, not empirically assumed.
- Step 3: Anchor your bias profile using machine-verifiable domains where quality ground truth is computable. This extends your reach beyond surface features into deeper biases like preferring confidence over correctness.
- Step 5: Stress-test with adversarial search for any remaining exploitable gaps. Iterate until the adversary can't produce machine-verifiably-bad outputs that score well.

**What you can measure with full confidence (no humans, no assumptions):**
- The judge's sensitivity to formatting, spelling variants, contractions, structure reordering, whitespace, punctuation — all constructively provable.
- The judge's sensitivity to its own prompt phrasing, rubric presentation, and reference formatting.
- The judge's willingness to score factually incorrect, self-contradictory, or non-functional outputs highly, and which surface features enable this.

**What you can measure with high confidence (mild transferability assumption):**
- Bias coefficients learned in machine-verifiable domains (math, code, facts) applied to open-ended domains. Testable: check if the same perturbation effects appear in both.

**What you honestly cannot measure without humans:**
- Deep biases in purely subjective domains (creative quality, strategic soundness, nuanced helpfulness) that don't manifest in machine-verifiable domains and aren't captured by surface-level perturbations. This is the irreducible remainder. You should be transparent about its existence, but it's a small slice of the total bias surface, and everything outside it is measurable with the methods above.

**The honest trade-off:** Removing humans narrows the provably detectable bias surface. But it doesn't collapse it. The largest, most exploitable biases (length, formatting, position, confidence, prompt sensitivity) are all catchable without a single human rater. The methods are cheaper, faster, more reproducible, and have no inter-annotator reliability concerns. What you lose is coverage of subtle subjective biases. What you gain is a fully automated, fully scalable, fully reproducible bias detection pipeline.
