# Decision log

This is a **retrospective reconstruction** from notebooks, uploaded artifacts and recorded reviews, consolidated 11 December 2026. Sequence is known; exact run start times were not consistently logged. These entries are not backdated Git commits, a formal preregistration, or proof of independent human review.

## D01 — Build a tiny language model first

**Choice:** learn training/evaluation with a character bigram baseline, then a fixed-context network. **Reason:** expose the loss, data split and optimization loop before using a large pretrained package. **Trade-off:** these models cannot produce fluent instructions; their role is educational. **Evidence:** Labs 01/02 and user-log metrics. **Outcome:** progressed to context and causal attention.

## D02 — Control the context comparison

**Choice:** compare one and eight preceding characters with fixed architecture dimensions, target positions and training recipe. **Reason:** changing parameter count and context simultaneously would obscure interpretation. **Trade-off:** padding makes effective activity differ. **Evidence:** Lab 02; user-reported validation 2.541 versus 2.027 at 1,000 steps. **Outcome:** retained as a learning experiment, not a research result.

## D03 — Test masking by perturbing the future

**Choice:** change only the last token representation and inspect earlier outputs. **Reason:** an implementation-level causality test is more direct than judging generated text. **Trade-off:** a passing toy test does not verify an entire production model. **Evidence:** reconstructed attention demo and original console-log record. **Outcome:** masking prevented future access in the diagnostic.

## D04 — Separate prompting quality from fine-tuning gains

**Choice:** add examples and an explicit output contract to the synthetic task's no-training comparison. **Reason:** a weak prompt made the baseline look unnecessarily poor. **Trade-off:** the additional prompting results are console-log evidence rather than a fully archived controlled suite. **Evidence:** synthetic reports and learning-log metrics. **Outcome:** documented prompt strength as a necessary baseline; did not attribute every difference to LoRA.

## D05 — Move to public real data and remove duplicate texts

**Choice:** use BANKING77 training data, normalize text, remove four repetitions and preserve separate reference/development/probe IDs. **Reason:** move beyond a constructed routing task and protect exact split disjointness. **Trade-off:** the historical probe became reused during exploration; semantic overlap remains possible. **Evidence:** split and subset manifests. **Outcome:** all later BANKING77 findings remain explicitly exploratory; official test excluded.

## D06 — Match exposure before comparing repetition with diversity

**Choice:** compare 308 repeated examples with 1,232 unique examples at equal nonpadding tokens, supervised tokens and updates. **Reason:** otherwise a “more data” effect could simply mean more training work. **Trade-off:** the repeat counts required length adjustment; padded shapes and FLOPs were not exactly equal. **Evidence:** early pilot summary and archived notes. **Outcome:** aggregate ties were not presented as equivalence.

## D07 — Enforce the canonical label contract

**Choice:** restrict generation to valid JSON answers from a label trie. **Reason:** plausible aliases and wrong output labels were counted as errors under the real classification contract. **Alternative:** silently map aliases afterward. **Why rejected:** that would change the task without a declared rule. **Trade-off:** local greedy trie decoding is not global sequence-likelihood optimization. Version drift also limits the early free/constrained contrast. **Outcome:** format validity improved; most semantic errors remained.

## D08 — Introduce strong inexpensive controls

**Choice:** run TF-IDF/SVM and frozen MiniLM prototypes on the same selected examples. **Reason:** establish whether generative adaptation was a sensible use of compute. **Trade-off:** different architectures and pretraining prevent a controlled architecture comparison. **Evidence:** CPU prediction records. **Outcome:** strong CPU scores changed the direction away from repeating the same data-size experiment.

## D09 — Prepare, but do not claim, adapter-allocation results

**Choice:** prepare a rank-one all-linear alternative near the query/value recipe's trainable parameter count. **Reason:** inspect whether adaptation capacity placement might matter. **Trade-off:** rank and module placement both change. **Evidence:** Lab 06 notebook and earlier review. **Outcome:** no completed pretrained result archive; explicitly marked unexecuted rather than counted as progress in accuracy.

## D10 — Test coverage selection across consumers

**Choice:** select by random, lexical and semantic coverage; retain class cores and token-length strata. **Reason:** test whether cheap coverage signals transfer into downstream utility with fewer length confounds. **Trade-off:** labels are used; this is not annotation-free selection. The fixed candidate pool and familiar greedy methods limit novelty. **Evidence:** nine manifests and CPU/LoRA scores. **Outcome:** proceeded to a controlled 18-fit grid.

## D11 — Separate subset randomness from optimizer randomness

**Choice:** three selection blocks, each with two optimizer seeds. **Reason:** optimizer repeats alone do not measure selection variability. **Trade-off:** only three blocks on one task; no reliable population inference. **Evidence:** 18 raw prediction files and run metadata. **Outcome:** lexical gains were modest; observed proxy recommendation mismatch was too small to support the proposed broad research story.

## D12 — Inspect training duration through stateful continuation

**Choice:** continue the six preselected block-1 models from epoch 1 to 4, saving epoch 2/4 state. **Reason:** examine the one-pass endpoint without spending on another 18-fit grid. **Alternative:** fresh full-grid retraining. **Why rejected:** unnecessary cost for this diagnostic. **Trade-off:** fourfold exposure, one block, adaptive reuse of the same probe. **Evidence:** Lab 08 metadata, endpoints and frozen parent hashes. **Outcome:** large duration gains, but still no new selection algorithm.

## D13 — Reject an apparent confidence correction

**Choice:** check both the mathematics and closest work before a GPU confidence study. **Reason:** mask normalization, calibration transfer and learned confidence correction already had substantial overlap. **Evidence:** algebra check and literature ledger. **Outcome:** restoring removed probability mass was recognized as recovering ordinary sequence likelihood. No correctness calibration or novel method was claimed.

## D14 — Use saved outputs to test cascade feasibility

**Choice:** run CPU paired-error, gate, limited-refresh and checkpoint-history replays before collecting more LLM scores. **Reason:** existing predictions made cheap falsification possible. **Trade-off:** the historical query panel is reused and gate features are limited. **Evidence:** routing tables and analysis implementations. **Outcome:** oracle complementary value existed, but tested gates did not reliably exploit it against MiniLM.

## D15 — Complete the missing MiniLM-margin control

**Choice:** recover the frozen encoder scores on CPU, verify the model's underlying tensors and require exact prediction reproduction. **Reason:** the earlier gate lacked the cheap model's own confidence signals. **Trade-off:** standardized feature recipes differ from earlier unscaled gates; comparisons are reported within each recipe. **Evidence:** 23,679 matching predictions, tensor provenance, paired feature effects. **Outcome:** only +0.173 pp for one policy at 7.06% LLM calls, below an earlier +0.332 pp cheap-only comparator's mean.

## D16 — Close the branch and publish the engineering evidence

**Choice:** finish a transparent portfolio repository rather than pursue another GPU sweep. **Reason:** no distinct method or independently supported publication contribution survived the current evidence. **Trade-off:** the project ends without a paper, but with reusable engineering and reproducible negative diagnostics. **Outcome:** v1.0 portfolio snapshot, explicit limitations and an unimplemented v2 roadmap. No publication, production-readiness or independent human verification is claimed.
