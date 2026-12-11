> Historical record, superseded by [the final project report](../PROJECT_REPORT.md). Any proposed next run below describes the decision at that earlier stage, not a current instruction.

# Go/no-go memo: confidence transfer across changing label sets

Date: 11 December 2026 (India time)
Decision: **NO-GO for treating the current framing or mask-normalization correction as a novel paper contribution. HOLD GPU inference until there is a method-level delta.**

This is a research allocation decision, not a proof that all possible work in the area is exhausted. The specific paired schema-change setting may still contain an interesting gap. No new algorithm or empirical advantage has been established here.

## Question under review

Can a fine-tuned LLM keep its confidence-based answer/defer decision reliable when its allowed class set changes, without retraining the LLM or obtaining new calibration labels for every class-set configuration?

The practical motivation is sound. However, the generic ingredients—calibration transfer, learned confidence correction, label-set changes, trie-based label scoring and pre/post-mask probability accounting—have substantial prior art. A new model family, LoRA adapter or intent dataset would not by itself supply a strong contribution.

No GPU calls, LLM inference, new training or paid model APIs were used in this review. Five CPU algebra checks ran in less than one second. These are constructed probability examples, not new experimental findings about LLMs.

## Closest primary work and actual differences

C01 — **Cook & Song**, arXiv:2611.25289v1. Section 3.3 already defines full-label likelihood, decision-only scoring and locally normalized probability trees. The evaluation includes classifier calibration; its label sets are static. Our proposed cross-registry operating-point test differs in protocol, but recycling its scores would not be a new scoring method.
https://arxiv.org/html/2611.25289v1

C02 — **Parvatikar**, UncertaiNLP 2026. The paper studies uncertainty before/after a grammar mask and recommends retaining information about permitted probability mass. Its constructed refusal contrast has important positional and prompting limitations. It rules out claiming generic masking-induced uncertainty distortion or recording legal mass as our invention; it does not establish behavior on every ordinary intent-routing workflow.
https://aclanthology.org/2026.uncertainlp-main.26.pdf

C03 — **Tu et al.**, ICML 2024. Section 5.1 explicitly evaluates calibration when source and target label sets differ; section 5.2 varies semantic hierarchy. Temperature scaling is a serious transfer baseline. These are VLM recognition experiments rather than autoregressive LoRA classification, so the exact mechanism differs. Nevertheless, generic calibration transfer across label sets is already studied.
https://arxiv.org/html/2402.07417v2
Publisher record: https://proceedings.mlr.press/v235/tu24a.html

C04 — **Thermometer**, ICML 2024. Section 4 learns a representation-based temperature predictor using labeled source tasks and infers temperature for target-task prompts without their labels. A small learned calibrator that transfers is therefore not sufficient novelty. Its dependence on internal representations and source-task training distinguishes it from an output-only calibrator.
https://arxiv.org/html/2403.08819v2
Publisher record: https://proceedings.mlr.press/v235/shen24c.html

C05 — **Dhar, Sarawagi & Agarwal**, Findings IJCNLP-AACL 2026, *Towards Universal Calibration for In-Context Classification*. CalibFormer learns confidence from prediction-derived features and labeled in-context demonstrations, handles multi-token labels through a trie and evaluates transfer to unseen models/tasks including intent routing. This is a close baseline for our generic feature-calibrator idea. It uses target-context labels in demonstrations; that is not a guarantee for arbitrary new schemas with no labeled target examples.
https://aclanthology.org/2026.findings-aacl.224.pdf

C06 — **Adaptive Temperature Scaling**, EMNLP 2024. The method predicts token-dependent temperature using hidden features and calibrates after fine-tuning. Calling a context-dependent calibration head a new method would need a specific additional contribution.
https://aclanthology.org/2024.emnlp-main.1007.pdf

C07 — **Guo et al.**, ICML 2017. Positive scalar temperature scaling is an established baseline. Only its publisher abstract/metadata was inspected in this pass; it is not logged as a complete paper read.
https://proceedings.mlr.press/v70/guo17a.html

U01 — **Coverage Hides Churn**, discovery identifier 2611.07502, is a potentially direct collision. Primary abstract, HTML and PDF retrieval failed. Mirrored summaries and their venue claims are not used as decisive evidence. Its unresolved status is an additional reason to withhold a novelty claim, not evidence that the work is absent.
https://arxiv.org/abs/2611.07502

Read depth is targeted methods/result inspection for six primary full texts, not complete human deep reading of all papers or supplements. All human-verification fields remain pending. The search is bounded and cannot establish global absence of prior art. No novelty score or acceptance prediction is assigned.

## Mathematical check: what the apparent correction actually does

Let p_t(v) be the unmasked next-token probability at a particular prefix, A_t the allowed next tokens, and Z_t = sum_{v in A_t} p_t(v). Local constrained decoding uses q_t(v) = p_t(v)/Z_t for permitted v.

For one complete chosen label path y:

    log p(y | prompt) = sum_t log q_t(y_t) + sum_t log Z_t.

Thus multiplying back every path normalizer exactly reconstructs the existing raw sequence likelihood. It does not create a calibrated correctness probability. This identity requires the same prefix, token path, stop convention and complete accounting at all scored positions. Skipping forced positions reconstructs a decision-only score instead, not the full path likelihood.

There are three distinct distributions:

1. The original model's probability of a complete token sequence.
2. The product of locally renormalized token probabilities along a trie path.
3. The original model's probability conditioned globally on the set of complete legal strings.

The second and third generally differ. A toy two-label tree gives local probabilities A=0.60, B=0.40, but raw complete-label likelihoods A=0.06, B=0.36. Global conditioning gives A=0.142857, B=0.857143. Undoing the local normalizers returns 0.06 and 0.36 exactly. Both rank distortion and its likelihood reconstruction are established topics; the toy example is a sanity check, not a novel theorem.

A second example produces the same post-mask A/B distribution (0.9, 0.1) when legal mass is 1.0 and when it is 0.01. Post-mask scores alone cannot recover the removed mass. Even observing removed mass does not reveal actual correctness without information or assumptions about outcomes.

A third check constructs two worlds with identical model scores and opposite correct labels. The acceptance rule has zero error in one and complete error in the other. This is a basic identifiability warning: a label-free universal reliability guarantee cannot follow from score normalization alone. It is not a new impossibility result.

Five checks passed, including cancellation over 1,000 generated positive-probability paths, local/global rank difference, post-mask information loss and zero-mass rejection. Exact code and outputs are included.

## Concrete method definition and why it is currently a baseline

A feasible prototype would predict correctness for a fixed classifier using a regularized logistic model over:

- the selected class's label-level confidence;
- top-two margin and normalized label entropy;
- permitted probability mass at decision nodes;
- number of candidate labels and decision-path depth.

A concrete specification is c_hat = sigmoid(beta_0 + beta^T phi), with phi = [logit(c), top1-top2, H/log(K), mean_decision(log Z_t), log(K), D]. Here c is the fixed classifier's selected-class probability, K is the candidate count and D is the number of decision nodes. Clamp probabilities away from 0 and 1, standardize using source statistics only, and fit mean binary cross-entropy plus an L2 penalty of 1 on the non-intercept coefficients. This fixed regularization is a prototype choice, not an optimized setting. Fit only on labeled source queries/configurations and freeze it before target-query/target-configuration evaluation. The target is 1[predicted_label = true_label], not next-token correctness. Holding the classifier's predicted label fixed isolates confidence adjustment from changes in classification accuracy.

This is **baseline B7**, not our claimed new algorithm. Its learned correction overlaps universal/feature-based calibration; its legal-mass inputs overlap pre-mask uncertainty work. Appending schema features without a demonstrated distinct mechanism is insufficient.

Candidate labels appearing in the prompt also affect the raw model distribution. Cached logits collected with the 77-label prompt cannot generally be reused as if they came from a rewritten 32-label prompt. Pure mask-only renormalization is a useful diagnostic; realistic prompt-plus-mask changes require new forward passes. New label paths absent from the cache also require additional scores. This invalidates an overly optimistic “cache once and evaluate arbitrary future schemas” compute claim.

## Baselines required before a future claim

| ID | Baseline | Role and qualification |
|---|---|---|
| B0 | Original classifier confidence | Reference operating rule; explicitly name local-tree or globally conditioned label scores. |
| B1 | One source-fitted scalar temperature | Cheap calibration-transfer baseline; fixed at target time. |
| B2 | Target-schema refitted temperature | Labeled-target diagnostic reference; it violates a zero-new-target-label budget and must not be advertised as budget-matched. |
| B3 | Raw full-label likelihood and its legal-set normalization | Established scoring; not automatically a correctness probability. |
| B4 | Pre-mask uncertainty / permitted mass | Established signals; test whether they already explain the effect. |
| B5 | Thermometer | Relevant learned-transfer comparator; account for source training and internal-feature requirements. |
| B6 | CalibFormer or a faithful, clearly scoped adaptation | Close prediction-feature comparator; account for labeled demonstrations and model/data collection costs. |
| B7 | Small schema-feature logistic correctness model | Cheap prototype; report as a baseline until there is a specific novel delta. |

For this list, methods with different label predictions must be analyzed as different classifiers. To compare calibration scores alone, evaluate their confidence in the same fixed prediction. Temperature-scaling a complete-label score vector is not interchangeable with temperature-scaling token distributions before multiplying paths. Binned ECE alone is not enough: include proper probability scores and error-versus-acceptance curves.

## Re-entry criteria: what would justify a small pilot

A future proposal must identify all of the following:

1. A precise failure that the closest methods do not already address under the same information budget.
2. A specified correction beyond reconstructing raw likelihood or rebranding an existing calibrator.
3. Primary-source resolution of U01 or an explicit documented limitation on the resulting novelty claim.
4. A real deployment condition where prompt and mask agree; an effect confined to inconsistent contracts is not the intended contribution.
5. A way to separate normalizer changes, prompt-conditioning changes, changing task difficulty and actual correctness. Arbitrary label merges/splits can change the task itself and cannot be treated as harmless formatting.
6. A prospective held-out query/configuration protocol. Reusing the same queries across schemas gives paired observations, not additional independent examples.

Until then: NO-GO for another GPU notebook on this question. The generic question is technically feasible but not an established original contribution.

## Smallest future compute contract, only if the gate is reopened

- No new LLM training. Reuse one predetermined saved 0.5B adapter first; do not choose it by the best target score.
- A tiny engineering smoke batch estimates real forward calls, prefill work, storage and time. All-label trie scoring may cost substantially more than greedy generation.
- Initial hard cap: 20 minutes of GPU time, including score collection and saving. This is a limit, not a promise that a particular grid fits. Reduce the planned grid or stop if the estimate exceeds it.
- Record sufficient per-node legal-token log probabilities, normalizers and scalar summaries for the predeclared schemas; avoid saving full vocabulary logits unnecessarily.
- Compute splits, calibrator fitting, paired metrics and plots on CPU after caching the scores. Existing Lab07/08 response text does not contain these probability traces.
- Measure primary selective risk = errors among accepted predictions together with acceptance rate; a tiny acceptance fraction must not be presented as an unconditional improvement. Freeze thresholds/source fitting and account for query/configuration dependence.
- Faithful learned-transfer baselines may require substantial source-model trace collection. Availability of reusable author checkpoints/traces has not been established here. Do not silently omit them or call a small reimplementation equivalent to the full published system. Resolve this cost before committing to a method benchmark.
- Future generality evidence would need another task and model family, independent evaluation and a separate budget. The 385 development rows and historical probe are exploratory; do not relabel them a pristine final test.

No new score collector was built or run. No 20-minute pilot is being requested from the user now.

## What this means for the project now

Lab07 and Lab08 remain completed engineering assets. Lab08's block-1 lexical LoRA model reached 70.88% exploratory probe accuracy at four epochs, and all six continuations completed. Those are experimental results, not evidence that a new calibration method exists.

The current research decision is to reject the broad calibration-transfer framing and retain the precise scoring/measurement lessons. The next CPU task is a method-level contribution proposal with a concrete failure case against B1/B4/B5/B6 and a demonstrably different correction. If that cannot be stated, leave this branch and screen a different post-training problem before using GPU again. A larger model, more seeds, or a new name for the same correction does not reopen the gate.

## Files and reproduction

- `closest_work.csv` and `source_status.json`: explicit read depth, overlap, unresolved lead and pending human checks.
- `check_correction.py`: standard-library CPU checks; `python check_correction.py` regenerates `algebra_results.json` and runs the five checks.
- `checks.txt`: actual test output. Constructed examples must not be cited as empirical LLM measurements.

This memo is a bounded assistant-led source/math review, not independent peer review, a preregistration, an exhaustive systematic review or a novelty certificate.
