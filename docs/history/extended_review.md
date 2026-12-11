> Historical record, superseded by [the final project report](../PROJECT_REPORT.md). Any proposed next run below describes the decision at that earlier stage, not a current instruction.

# Extended research screen and offline experiment results

11 December 2026, India time

## Decision first

**Do not launch another BANKING77 GPU sweep.** The longer investigation produced new offline evidence, but no publication-ready original method. The broad confidence-transfer proposal remains closed in its current form. Generic selection, prefix reuse, permutation consistency and model cascades also have close prior work.

The most concrete remaining working question is: **Can a tiny LoRA model be trained to provide useful corrections to a stronger cheap encoder, with those corrections identifiable before invoking the LLM, under a fixed total budget?** This is a candidate to refine, not a novelty claim. Cascade-aware training and learning to defer already cover major ingredients. A smaller model, BANKING77 or an India-specific setting would not create the missing contribution.

The completed CPU probes show why this question needs care: the LoRA model has complementary correct answers, but our gates do not reliably find them against MiniLM. We also tested cheap router refresh and a historical-checkpoint acquisition heuristic; neither supplies a convincing next method. There is **no approved GPU experiment** in this packet.

## What actually ran

Four executable analyses reused the original Lab 07 and Lab 08 archives. No LLM was run, no adapter was trained, no paid API was called and no GPU was used. We did refit three inexpensive TF-IDF classifiers on CPU to recover their margins. All **7,893 predictions** from those replays matched the corresponding saved outputs exactly.

Inputs remain the same: 385 development and 2,246 historical exploratory-probe queries, one selection block, three selection policies and two optimizer seeds. These are six LoRA fits on overlapping data, not six independent datasets. The official test was not opened.

The output tables contain 48 paired-outcome rows, 96 initial gate rows, 51 margin-follow-up policy rows, 1,098 router-refresh replay rows and 1,092 checkpoint-history replay rows. **These counts are policy evaluations and reused conditions, not thousands of new LLM training experiments.** Each refresh study has 20 acquisition seeds; those seeds measure variability of query selection on the same panel.

Six integrity tests check query alignment, unequal-class macro averaging, oracle accounting, query-order validity, exclusion of unpurchased future labels and consistency between tables and summaries. All pass. The history replay additionally passes 54 hidden-future-label perturbation checks.

## New result 1: complementary answers exist, but are not automatically useful

The following figures average the three block-1 policies and two optimizer seeds. They are not the older three-block Lab 07 headline averages. All accuracy numbers are macro accuracy, averaging the 77 intents equally.

| Comparison against MiniLM | Epoch 1 | Epoch 4 |
|---|---:|---:|
| MiniLM alone | 83.68% | 83.68% |
| LoRA alone | 51.87% | 69.64% |
| Perfect chooser: gain over MiniLM | +3.27 pp | +4.83 pp |
| Sparse-feature learned gate: gain over MiniLM | +0.04 pp | -0.60 pp |

A perfect chooser sees gold labels and chooses whichever model is correct. It is an upper bound, not an implementable router. At epoch 4, each LoRA fit rescues 103–117 of MiniLM's errors, while replacing all MiniLM answers would spoil 404–469 answers that MiniLM got right. Routing must distinguish those cases.

The initial gate fits a ridge regressor on development outcomes. Its target is signed benefit: +1 when LoRA alone is right, -1 when only the cheap model is right, and 0 otherwise. Features are cheap-model predicted labels, agreement and query length. It calls LoRA only when predicted benefit is positive. Probe gold labels never enter fitting or gate features. Alpha is fixed at 10; no probe-based hyperparameter search was performed.

This gate helped a weaker TF-IDF starting point by 2.83 pp at epoch 4, but it failed against MiniLM. That distinction matters: beating an unnecessarily weak starting point would give an inflated impression of progress.

## New result 2: richer cheap signals did not rescue this gate

We reconstructed TF-IDF's top decision score and top-two margin. These are SVM scores, not calibrated probabilities. MiniLM's own similarity margins were not present in the saved predictions and were not reconstructed here. We added the TF-IDF scores to the gate and compared error-only routing, signed-benefit routing, cheap-model disagreement and a separate cheap-only switch.

| Epoch-4 policy | Mean gain over MiniLM | Mean fraction sent to LoRA |
|---|---:|---:|
| Cheap-only MiniLM/TF-IDF switch | +0.33 pp | 0% |
| Signed-benefit gate with TF-IDF margins | -0.36 pp | 14.23% |
| Route when cheap models disagree | -1.63 pp | 23.27% |
| Signed-benefit gate, development top 10% threshold | -0.13 pp | 8.93% |
| Cheap-error predictor, development top 10% threshold | -0.67 pp | 8.73% |

Quantile thresholds were selected from development scores and then frozen; probe call rates can differ. The cheap-only switch predicts whether to use TF-IDF instead of MiniLM. Its average spans three subset conditions; the LLM rows span those same three subsets and two optimizer seeds. No significance or reliable improvement is claimed for the small cheap-only gain.

This adaptive follow-up was chosen after seeing the sparse gate fail. Its purpose is diagnosis. It does not establish that all possible routers fail, or that richer MiniLM signals would be unhelpful.

## New result 3: more accurate fallback does not make refresh automatically beneficial

We replayed a deployment transition from epoch-1 to epoch-4 LoRA. A source gate is fitted with the old development outcomes. Query policies then choose 16, 32 or 64 development cases on which the new fallback's correctness is revealed. A ridge correction estimates the change in benefit. Unqueried epoch-4 labels cannot enter the update. Query policies use old scores or cheap-model disagreement; they cannot inspect future correctness.

| Epoch-1 to epoch-4 policy | New outcomes revealed | Mean gain over MiniLM |
|---|---:|---:|
| Keep epoch-1 gate frozen | 0 | +0.09 pp |
| Refit gate using all development outcomes | 385 | -0.60 pp |
| Uniform refresh | 64 | -1.59 pp |
| Boundary-first refresh | 64 | +0.08 pp |
| Cheap-disagreement-first refresh | 64 | -0.77 pp |

Boundary-first at 64 outcomes is not better than the frozen source gate in this descriptive mean. The full-data gate is an empirical comparator, not an oracle: it can overfit or have insufficient features. The best possible chooser is a different object.

Uniform refresh often shifts the learned gate toward more LoRA calls without identifying helpful cases sufficiently well. That is an interpretation of these outputs, not a proven causal explanation. A production recommendation would require an independent policy-selection set and a measured cost model.

We then used epoch-1 and epoch-2 development outcomes as historical information to refresh an epoch-2 gate for epoch 4. Prioritizing cases whose correctness flipped between the earlier checkpoints gave **-0.74 pp** at budget 64; boundary-first gave **+0.02 pp**; the frozen epoch-2 gate gave **-0.16 pp**. This simple checkpoint-history heuristic is not supported as a useful method here. All policies were allowed the same already-collected historical outcomes; their acquisition cost remains a shared prerequisite, not free future information.

## Literature screen: what is already covered

The source ledger distinguishes eleven targeted primary full-text inspections, one publisher abstract and four unresolved leads. This is not an exhaustive novelty certificate or independent human review.

| Direction | Closest inspected work | Current decision |
|---|---|---|
| Count selection and training compute together | P01, P03 | Established framework; no-go as a generic contribution |
| Study selector behavior later in training | P02 | Broad overlap; same-task continuation differs, but needs stronger evidence and a method |
| Avoid recomputing shared prompt prefixes | P04, P05 | Core mechanism already exists |
| LoRA training for permutation consistency | P06 | Generic method already studied |
| Use a cheap classifier plus an LLM | P07, P08, A01 | Existing field; our tested gates do not beat the strong baseline |
| Refresh routing after model changes | P09, P10, P11 | Existing adaptation and active-evaluation ingredients; current heuristics unpromising |

P01 explicitly discusses its one-epoch limitation; P02 studies sequential task adaptation rather than exactly our one-task continuation. Neither distinction means that merely adding epochs is a novel selection algorithm. P04 concerns paired preference tuning; P05 generalizes shared training computation across tree branches. The repeated 77-label prompt motivates an engineering optimization but not an invention of prefix sharing.

P07 changes the small LM's loss with awareness of a cascade. P08 uses uncertainty/text features to predict base-classifier errors and includes a weaker-overall LLM. Our signed-benefit target differs from predicting cheap errors alone, but that distinction is not asserted as new; U04 may overlap directly. P09 uses forgetting to adapt routing statistics, P10 handles changing model inventories, and P11 studies efficient active evaluation with acquisition-bias correction. We have not reproduced these full systems.

U01 concerns schedule-level prefix reuse; U02 potentially concerns sparse routing adaptation; U03 potentially concerns certified update promotion; U04 potentially concerns gain-based translation routing. Primary retrieval was blocked or failed. Their discovery summaries are not adopted as verified methods, numerical results or venue evidence. They must be resolved before making a novelty claim in those directions.

## The next research decision, made concrete

**Close the current BANKING77 selector project as a completed engineering pilot.** Preserve it for your CV: LoRA, checkpoints, controlled budgets, constrained decoding and artifact auditing are valuable demonstrated skills. Do not call this a completed paper or a novel selection method.

For a potential continuation, investigate *learnable residual value*: training a fallback to repair identifiable errors of a strong cheap model, rather than optimizing its standalone accuracy. The next design must specify what it adds beyond cascade-aware losses, hard-example selection and existing gain prediction. The current replay does not approve that design.

The first concrete missing control is MiniLM's own top-two similarity margin. Recover it on CPU from the exact frozen encoder and subset prototypes, and verify all saved label predictions before using the scores. This requires fresh encoder inference or a complete embedding cache, not response-text calibration or GPU training. Then compare signed benefit, cheap-error prediction and a no-LLM policy on the same fixed development protocol. This is baseline completion, not a paper contribution.

Only after that control supports useful routing should we spend time on a distinct training method. Candidate selection must use cross-fitted cheap-model errors on training data, not in-sample cheap predictions. Compare at least uniform sampling, class/length-matched hard-example sampling, and the proposed residual-aware rule. Match total forward/backward work as well as reporting answer-token counts; selection and scoring overhead count too. A successful result must beat the strongest cheap-only alternative, not merely TF-IDF.

Before any GPU notebook: (1) resolve the closest method overlaps, (2) write a precise algorithmic difference, (3) freeze a new confirmatory evaluation protocol with disjoint query groups, (4) measure a small timing smoke and define a hard runtime cap. Reusing the historical probe for analysis does not make it unseen again. Fresh data or an honestly reserved split is needed for confirmatory work; do not turn the official test into another tuning panel.

Stop this continuation if stronger cheap signals still cannot identify benefit, a faithful existing baseline explains the improvement, or the proposed rule is only renamed hard-example mining. In that case, change the research problem before more training. A top-tier submission is not currently justified; no acceptance probability is assigned.

## Reproducibility and limits

The ZIP includes executable analyses, integrity tests, source ledger, exact tables, summaries and a study walkthrough. Keep the two original result ZIPs; weights and source dataset text are not duplicated into this package. RUN_CPU_REPLAY.md contains commands and tested versions.

The numerical analyses are fast because saved model outputs already exist. A longer literature review does not imply long CPU runtime, and replaying many policies does not create new independent model evidence. No confidence intervals, significance claims, latency benefits or quota-reset predictions are made. The negative findings are conditional on this task, these checkpoints, these features and these gate families.
