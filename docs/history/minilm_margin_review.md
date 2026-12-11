> Historical record, superseded by [the final project report](../PROJECT_REPORT.md). Any proposed next run below describes the decision at that earlier stage, not a current instruction.

# MiniLM confidence baseline: completed CPU follow-up

11 December 2026, India time

## Decision

**The missing baseline is now complete. It does not provide a strong reason to resume GPU training on the current BANKING77 cascade.**

Adding MiniLM similarity scores yields a small favorable result for one fixed error-prediction policy: **+0.173 percentage points** over MiniLM alone, using LoRA on **7.06%** of probe queries. This policy reaches **83.85%** mean macro accuracy, versus **83.68%** for MiniLM alone. Four of six conditions improve, one ties and one declines. These are descriptive results, not statistical significance or an independently confirmed gain.

The earlier unscaled cheap-only MiniLM/TF-IDF switch averaged **+0.332 pp**, reaching about **84.01%** without LLM calls. The small new LLM gain does not beat that historical comparator's mean. Different gate fitting recipes are involved; this is a practical baseline comparison, not proof of a universal ordering.

Keep the completed project as engineering evidence. Do not start another selector sweep, router-threshold search, or residual-LoRA training run based on this result. It has not established an original algorithm or a paper contribution. No new research question is certified as novel here.

## What was recovered and verified

- Encoded **9,999 unique rows** on CPU using the original frozen MiniLM recipe: max length 256, mask-weighted mean pooling, L2 normalization and normalized intent prototypes.
- Reconstructed all nine saved subset conditions. **23,679 / 23,679 evaluation predictions match exactly.**
- Refit three TF-IDF classifiers to recover their decision scores. **7,893 / 7,893 predictions match.**
- Saved every 77-intent cosine-score vector and the top score, top-two margin and score standard deviation. Cosine similarities are **not calibrated correctness probabilities**.
- Verified the pinned encoder's tensor values. The local serialized file has a different byte hash, but all **103 shared tensors are bit-identical** to the publisher's revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The publisher file additionally stores the standard position-index buffer. Its downloaded hash matches its advertised artifact hash.
- Original CPU encoder pass: **79.3 seconds**; truncated queries: **0**. The final replay uses the resulting cache. Setup, installation, provenance checks and other analysis add to total elapsed work.

No Colab runtime was accessed. No GPU, new LoRA inference, adapter training, official test evaluation or paid model API was used. Fresh encoder inference was performed on CPU; the LoRA answers came from the original result archives.

## Fixed policy comparison

Every learned gate fits the same 385 development queries. It is then evaluated on the same 2,246 historical probe queries. The three subset policies and two optimizer seeds share that query panel. They are not six independent tasks.

| Policy with MiniLM scores | Mean change over MiniLM | Mean LoRA call fraction |
|---|---:|---:|
| Signed benefit: ridge, positive threshold | -2.53 pp | 35.07% |
| Signed benefit: logistic, positive threshold | -1.44 pp | 17.35% |
| Error prediction, development top 10% threshold | +0.17 pp | 7.06% |
| Low MiniLM margin, development bottom 10% threshold | -0.01 pp | 8.68% |
| Error prediction, development top 25% threshold | -2.91 pp | 24.09% |

All planned families, feature conditions and thresholds are included in the CSV. The favorable error-prediction policy is highlighted after comparison, not claimed as a preselected winning method. Its 10% threshold was fixed from development scores; its probe call rate is about 7%, because the score distribution differs. We did not choose a threshold on probe labels.

The augmented error predictor at that threshold improves from **-0.310 pp** without MiniLM scores to **+0.173 pp** with them, a matched feature difference of **+0.483 pp**. The result shows that the recovered scores carry useful information for this policy. It does not show that a deployable cascade is consistently better than the strongest cheap alternative.

| Subset policy | Optimizer seed | Macro-accuracy change | Rescued queries | Harmed queries |
|---|---:|---:|---:|---:|
| random | 17 | +0.087 pp | 26 | 24 |
| random | 42 | +0.346 pp | 31 | 23 |
| lexical | 17 | -0.043 pp | 29 | 32 |
| lexical | 42 | +0.433 pp | 35 | 27 |
| semantic | 17 | +0.216 pp | 24 | 21 |
| semantic | 42 | +0.000 pp | 24 | 26 |

Rescued minus harmed counts determine micro accuracy. Macro accuracy weights intents equally; because the probe has unequal intent sizes, the sign or magnitude need not follow raw count differences exactly.

## Why these gate numbers differ from the earlier review

This follow-up uses source-fitted StandardScaler in every paired feature comparison. The earlier review's ridge gates did not standardize features. Keeping alpha fixed after changing feature scales changes effective regularization, so the old -0.60 pp or +0.33 pp figures are not the new matched baseline.

The analysis plan recorded the scaled pipelines before fresh score recovery. Both baseline and augmented variants use identical transformations and fitting rules. Do not replace an earlier result with a newer one silently, or attribute all between-review changes to MiniLM confidence. The per-rule feature-effect table is the appropriate comparison within this follow-up.

## What this resolves, and what follows

The missing features have now been recovered, verified and tested in the planned paired pipelines. The tested gates still do not demonstrate a useful, consistent gain over the stronger cheap alternatives. This does not establish what every earlier unscaled recipe would do with the new features; those recipes were not exhaustively swept here.

That is a conditional conclusion about these features, recipes and checkpoints. More expressive routers, other regularization values or training a specialist differently might behave differently. Those possibilities do not justify an open-ended sweep on an already-reused probe.

**Next project decision:** close this BANKING77 selector/cascade branch as the completed CV project. Any continuation toward a paper needs a concrete new training or selection mechanism beyond known cascade-aware training, hard-example mining and expected-benefit routing. Assess that mechanism and its closest work before spending more GPU. A revised task name or another gain on this probe is insufficient.

If a distinct method is developed, make a separate experiment plan with strong cheap-only controls, source-only fitting, a new confirmatory evaluation split and full selection/training/inference cost accounting. This follow-up is baseline completion, not that new experiment.

## Files and reproduction

The package includes the plan written before score recovery, executable analysis, six integrity tests, pinned-model provenance, full result tables, gate-score traces and reusable embedding/cosine caches. Original model weights and source query text are excluded; keep the two original result ZIPs. README.md contains the exact command.

This is retrospective exploration. No confidence interval, population-level claim, inference speedup, energy saving, new statistical guarantee or novelty certificate is reported.
