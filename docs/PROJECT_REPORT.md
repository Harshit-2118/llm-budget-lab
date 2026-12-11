# Project report

## Objective and final outcome

Build practical LLM engineering skills with intermittent free T4 access, and investigate whether careful training-data selection improves a small generative intent classifier. The engineering milestone is complete. The research branch was closed because the results and source screening did not establish a distinct publication contribution.

The outcome is useful beyond a single accuracy number: controlled subsets, stateful continuation, a constrained decoder, strong cheap controls, portable evidence and an explicit stop decision. The project demonstrates how to distinguish a working training pipeline from a validated research claim.

## Learning progression

1. **Bigram language model:** learned the embedding table, next-token cross-entropy, optimizer step and evaluation loop.
2. **Fixed-context feed-forward models:** compared one versus eight preceding characters with the same parameter count and target positions.
3. **Causal attention:** changed the last input position and tested whether earlier outputs changed. Correct masking prevented future access.
4. **Small transformer prototype:** user logs show validation loss falling from 4.362 to 1.941 over 2,000 steps for a 60,353-parameter model. Its original full training notebook/checkpoint is not archived; do not treat that log as a reproduced benchmark.
5. **Synthetic support-ticket LoRA:** learned chat formatting, assistant-only labels, JSON/schema/exact-match evaluation and checkpoint selection on validation.
6. **BANKING77 investigations:** moved from toy examples to real intent classification, controlled exposure, decoding diagnostics, coverage selection and longer training.
7. **CPU routing investigations:** tested whether saved LoRA outputs offered exploitable value beyond cheap classifiers, then recovered MiniLM confidence signals to complete the missing baseline.

The exact learning-log status is recorded in `evidence/learning_log_metrics.json`, with logged validation curves in `results/learning_curves_user_logs.csv`. Synthetic seeds 42, 17 and 123 have archived reports; duplicate uploads were not counted as additional experiments.

## Synthetic fine-tuning pilot

The generated task uses 256 training, 32 validation and 32 test examples, with arbitrary route IDs and priority fields. A tiny synthetic test is distinct from BANKING77's official benchmark test.

| Training seed | Selected validation exact accuracy | Synthetic test exact accuracy |
|---|---:|---:|
| 42 | 90.625% | 78.125% |
| 17 | 100.000% | 78.125% |
| 123 | 96.875% | 81.250% |

The original no-training prompt produced 0% exact accuracy. User-reported validation checks improved eight-shot prompting from 18.75% to 46.875% after adding an explicit contract. Those prompting checks are retained as console-log evidence, not a fully archived independent comparison. They motivated a stronger prompting baseline instead of attributing every gain to training.

The pilot proves that a small adapter can learn this constructed output contract. It does not show broad language competence, general production reliability, or a novel method.

## Data and split protocol

The official BANKING77 training CSV contains 10,003 examples across 77 intents. Four repeated normalized texts were removed, leaving 9,999 unique rows. The project partition is:

| Partition | Rows | Role |
|---|---:|---|
| Reference candidate pool | 7,368 | Selector construction and selected training examples |
| Development | 385 | Five examples per intent; diagnostics and gate fitting |
| Historical exploratory probe | 2,246 | Reused exploratory evaluation |

The earlier token-budget pilot used a 9,614-row training pool after reserving the 385 development rows. The later selector study reserved the 2,246-query probe as well, leaving 7,368 reference candidates. These are different stages, not inconsistent counts.

The official BANKING77 test was not used. Exact normalized-text overlap is zero; semantic near-duplicates and pretraining exposure remain possible. The probe had informed earlier exploration, so later results cannot be relabeled as pristine held-out confirmation.

## Equalized-exposure pilot and decoding diagnostic

An early pilot compared 308 unique examples repeated into 1,232 presentations with 1,232 unique examples. The repeat schedule was length-adjusted: 270 examples appeared four times, 19 five times and 19 three times. Both conditions processed 564,180 nonpadding tokens, 11,104 supervised tokens and 77 updates. Padding and optimizer trajectories were not exactly identical.

Unrestricted generation gave roughly 52.2–52.5% development accuracy in both conditions. A canonical-label trie raised these to roughly 54.5–55.6%. All four adapters' observed recoveries came from formerly invalid labels. However, Transformers and PEFT versions changed between the two evaluation sessions, with only an eight-output reload check per model; this was not a clean causal isolation of decoding.

CPU controls on the same early subsets reached 74.81% for larger-subset TF-IDF and 82.86% for MiniLM. This changed the next question from “does repetition work?” to “is our small generative adaptation recipe making good use of these examples?”

## Lab 07: controlled selector transfer

Each of three independently randomized selection blocks contains a shared four-example-per-intent core. Each method adds examples from four token-length strata to reach 16 examples per intent: 1,232 per subset. Methods are random, lexical coverage and semantic coverage. Each subset is used by two LoRA optimizer seeds, giving 18 fits and nine distinct subsets.

Within-block nonpadding-token differences were below 0.075%; all fits used 11,104 assistant target tokens. Equal tokens are not proof of equal FLOPs or wall-clock cost. The LoRA recipe uses rank 8, alpha 16, q/v projections, learning rate 2e-4, microbatch 2 and accumulation 8. One pass gives 77 successful updates.

| Selector | TF-IDF + LinearSVC | Frozen MiniLM prototypes | Qwen 0.5B LoRA |
|---|---:|---:|---:|
| Random | 76.36% | 81.60% | 51.62% |
| Lexical | 80.84% | 83.44% | 52.79% |
| Semantic | 80.58% | 84.01% | 52.60% |

These are probe macro accuracies. CPU averages span three selection blocks; LoRA also averages two optimizer seeds per block. Lexical LoRA improves 1.17 pp over random, but that small exploratory difference is not an independently established general selection effect. TF-IDF's recommended selector matches the best observed seed-averaged LoRA selector in all three blocks; MiniLM's mean observed recommendation regret is about 0.40 pp. This did not reveal the large proxy-transfer failure originally sought.

Recorded training totals: 35.85 minutes; saved evaluation sessions: 42.32 minutes; peak allocated training memory: 4.05 GiB. These exclude some setup, reload, I/O and interrupted-session costs.

## Lab 08: stateful continuation

The six block-1 fits resume their saved adapter, optimizer, scaler and RNG state. The candidate pool, selected subsets and learning rate remain fixed. Extra epochs use the predetermined shuffle rule `optimizer_seed + 1000003 * (epoch - 1)`. Evaluation uses the same 385 development queries at epochs 1, 2 and 4, and fixed probe endpoints at epochs 1 and 4. There is no epoch-2 probe result.

| Selector | Epoch-1 probe | Epoch-4 probe | Gain |
|---|---:|---:|---:|
| Random | 51.38% | 69.22% | +17.84 pp |
| Lexical | 52.22% | 70.88% | +18.66 pp |
| Semantic | 52.02% | 68.82% | +16.81 pp |

Every completed fit has 308 cumulative successful updates and 44,416 cumulative assistant target tokens, with zero recorded skips. Continuing added 36.82 training minutes and 22.34 evaluation minutes. Four passes use four times the cumulative exposure. The gain shows that the one-pass endpoint was not representative of this longer recipe, not that extra compute is free or that four passes are globally optimal.

Lexical remains strongest in this block. Semantic versus random reverses in the seed-averaged probe, but its per-seed signs disagree. One block cannot support a general ranking claim. CPU baselines remain stronger on this task.

## Research screening and confidence diagnostics

Changing-label-set confidence was explored as a new candidate. Primary source inspection found substantial overlap with label-set calibration transfer, learned calibrators and constrained-decoding uncertainty. Undoing a token mask's normalizers recovers the original sequence likelihood; it does not create a correctness probability. That correction was rejected as a novel method.

Offline routing used saved outputs to distinguish two questions: “is MiniLM wrong?” and “would LoRA improve its answer?” Epoch-4 perfect-choice headroom was about 4.83 pp, but that chooser sees gold labels and cannot be deployed. Initial learned gates failed to capture useful gain over MiniLM. Budgeted refresh and checkpoint-history query policies were also tested; they did not establish a compelling method.

The final confidence follow-up recovered 9,999 MiniLM embeddings on CPU. All 23,679 saved evaluation predictions across nine subsets matched exactly. The local weight file's byte hash differed from the pinned publisher artifact, but all 103 shared tensors were identical; the publisher artifact additionally stored a standard position-index buffer.

A fixed error-prediction policy with MiniLM scores gained 0.173 pp at 7.06% LoRA calls. Four of six conditions improved, one tied, one declined. An earlier unscaled cheap-only switch gained 0.332 pp with no LLM calls. Feature scaling differs between those recipes; within-follow-up paired feature comparisons are reported separately. This was baseline completion, not a positive publication finding.

## Final interpretation

The project succeeds as an LLM engineering study with auditable decisions. Its main scientific conclusion is scoped: more training materially improved this small generative recipe, while cheap controls and later diagnostics prevented overclaiming a selection or routing contribution. The original research branch is closed. Future work needs a distinct mechanism, source checking and independent confirmation, not another renamed sweep on the same probe.
