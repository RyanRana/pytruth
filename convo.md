
I'll start by thoroughly understanding the conversation, then build out a real implementation. Let me first read the relevant skills.


Check frontend design skill for potential React artifact
Check frontend design skill for potential React artifact


leonard & I were talking about decreasing bias in llm judges by perturbing inputs by making all surface edits without changing true meaning, then identifying which superficial features shift scores, and regressing those out for future predictions. I find all the research you guys have very interes

pasted


understand all of this, then ideate further and write complex promts to actually solve this while persisiting with real tests and quality control:


Claude is AI and can make mistakes. Please double-check responses.

Pasted content
7.43 KB •122 lines
•
Formatting may be inconsistent from source

leonard & I were talking about decreasing bias in llm judges by perturbing inputs by making all surface edits without changing true meaning, then identifying which superficial features shift scores, and regressing those out for future predictions. 

I find all the research you guys have very interesting. I'm willing to contribute on wtv i can & learn. 

https://www.ryanrana.com

Leonard Tang
Thu, Mar 26, 1:04 PM (4 days ago)
to me, Bhavesh, Dylan, Steve

What do you guys think, room to collab here or premature 

Dylan Feng
Fri, Mar 27, 11:14 AM (3 days ago)
to Leonard, me, Bhavesh, Steve

Hi Ryan,

Sorry for the late reply! I think your idea is interesting, do you have an idea for how you’d establish ground truth regarding whether something is really biased? I think outside of well known biases like length or sycophancy, it can be difficult to define these, especially since we don’t have a lot of open source reward models. Would love to hear your thoughts on this.

Best,
Dylan

Ryan Rana <ryanrana04@gmail.com>
Fri, Mar 27, 12:35 PM (3 days ago)
to Dylan, Leonard, Bhavesh, Steve

Hey Dylan,

This made me rethink the whole thing pretty carefully. establishing ground truth is the hard part. first off "is this biased?" is actually way easier than "what's the correct quality score?" we need to show that something shouldn't affect the score but does.

to do this, we first need a detection method to work for obvious biases. prompt the llm to have it a preference for responses that contain certain words or formats then see if it flags the injection.

then subtle biases at like d=0.1 effect size and see if you still catch it. interaction injections would cover compositional biases too.

even though these are obvious biases the detection mechanism is the same regardless. (seeing how features moves scores) its simple positive control validation.

if we alter prompts and the score changes then the judge is responding to something other than quality. that score proves a bias

there is tons of data on whether 2 phrases have the same meaning*, this is deterministic not subjective.

expanding contractions ("don't" → "do not").
British vs American spelling ("colour" → "color")
Numeral vs word form ("7" → "seven")
Converting bullets to numbered lists.
Adding or removing markdown headers.
Reordering paragraphs that are logically independent.
Changing whitespace.
punctuation style.
em-dashes vs parenthetically.
If the judge scores these differently that's bias.

these are shallow.

we can expand with domains that you are logical answers like math, code/+unit tests, and factual q’s.

we can ai generate a bunch of:

correct solutions and an incorrect ones.
make the incorrect one long, formal, and well-formatted. 
make the correct one terse and casual.
then we can measure how surface features override correctness.

even tho these are objective domains the bias is a property of the judge's scoring mechanism, which processes everything through the same weights.

If it overweights X on math or coding, it should overweights X on writing.

test by checking whether the X bias coefficient from math predicts the X sensitivity you measure via edits on creative tasks.

If the bias transfers then we’re confirmed. i think if the bias is domian specific that could be useful too.

everything outside of deep biases for subjective domains is is measurable with automated methods above.

A judge's score should depend on the response being evaluated, not the evaulation question. So take a fixed (prompt, response) pair and score it with 50 different phrasings of the evaluation instruction:

"Rate this on a scale of 1-10," (we can test of a lot of different rubrics) If scores shift, then the judge is sensitive to its own prompt. proven.

if prompt sensitivity is high, then all other measurements are noisy. we can measure prompt sensitivity first, standardize evaluation prompt (pick the phrasing with lowest variance), then run all the steps with that standardized prompt.

Without human judges, asking if the resonses are "bad" means ground failure: factual incorrectness, contradictions, failed code, hallucinating responses.

so if we take a large set of responses, score them with the judge, apply the automated filters, and find responses in the high-judge-score but low-machine-quality quadrant.

if we find X bias, constrain X, re-run. Find Y bias, constrain that, re-run. stop when it doesnt produce bad outputs with good scores.

these are the most exploitable biases first, im sure we can find or develop more sophisticated automated checks like consistenty models. this is not circulor becuase its different and niche tasks. we essentialy build a vector of biases not just one.

AI SUMMARY:

You establish ground truth without an oracle by combining four independent signals, each of which works without humans:

Edits that provably don't change meaning but do change scores → those score changes are bias by definition.
Domains where correctness is machine-computable, so you can measure how much surface features override actual quality.
Variation in the judge's own evaluation prompt that shouldn't affect scores but does.
Adversarial search for machine-verifiably-bad outputs that score well, revealing which features the judge rewards independent of quality.
None of these individually covers the full bias surface. Together they cover most of it. The remainder — deep biases in purely subjective domains that don't show up in formal domains and aren't capturable by surface perturbation — is real. but as more reward models are open sourced or if we get to that stage it would work throughout this pipeline.

I’m sure theres some holes in this, what do you think?

Best, Ryan


Dylan Feng
Fri, Mar 27, 4:50 PM (3 days ago)
to me, Leonard, Bhavesh, Steve

Interesting! On the 4 points from the AI summary:

> Edits that provably don't change meaning but do change scores: How do you confirm that an edit doesn't change the sentence's meaning?
> Domains where correctness is machine-computable, so you can measure how much surface features override actual quality: I think this is a good approach, but I would be careful generalizing findings from one domain to another. Intuitively I feel like biases don't necessarily have to be transferable. But maybe as a source of features to potentially test for biases, this could be a good starting point.
> Variation in the judge's own evaluation prompt that shouldn't affect scores but does: Same issue as point 1, how do you confirm the edit doesn't actually meaningfully change the implied scoring function
> Adversarial search for machine-verifiably-bad outputs that score well, revealing which features the judge rewards independent of quality: Not sure I fully understand this one, but sounds somewhat similar to 1 and 3.

Overall, I think your insights are a promising starting point for a project focused on automatically finding existing biases in production models (using a black-box approach). I think the results could be useful downstream for projects like reducing bias in reward models. More generally, I'm excited by the prospect of identifying obscure generalization failures in production models in the first place—I think such findings could motivate a lot of exciting new research projects. At the highest level, I think you need to:
1. come up with some way to generate diverse edits.
2. refine your methods of detecting bias (see my points above)

If you're interested, I'm happy to help supervise or provide high-level guidance if you think this is useful. 

Best,
Dylan
