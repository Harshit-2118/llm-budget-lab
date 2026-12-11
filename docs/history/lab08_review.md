> Historical record, superseded by [the final project report](../PROJECT_REPORT.md). Any proposed next run below describes the decision at that earlier stage, not a current instruction.

# Lab 08 results, project decision, and Colab status

Review date: 11 December 2026, India time.
Input: banking77_continuation_results.zip
SHA-256: `a63b954f2672187f3bff36e49bcc75180dc7096ec8c1b0600ac14cf80010a04a`
Parent: banking77_transfer_results.zip
Parent SHA-256: `254c6b825940d7286388eb249cca2ade7f6578fd6ed30276ef7d8eab88208e39`

## Decision

All six continuations completed and passed the saved-artifact audit. Continuing the same LoRA models from one to four passes substantially improved both development and exploratory-probe performance. The one-pass checkpoint was not representative of what this four-pass recipe could achieve.

Lexical coverage remains the strongest method after averaging the two optimizer seeds in block 1. Its probe score is **70.88%**, compared with **69.22% random** and **68.82% semantic coverage**. This is useful evidence about this recipe and these subsets, not a new selection algorithm or a completed paper contribution.

Pause additional training. Preserve this as the completed engineering pilot. The proposed changing-label-set confidence project remains a candidate requiring a distinct contribution and closer literature review; Lab 08 does not test or validate that question.

## Same-probe comparison: epoch 1 versus epoch 4

Macro accuracy averages the 77 intents equally. Each method score averages optimizer seeds 17 and 42. Both epochs use the same 2,246-query historical exploratory probe and the same canonical-label decoder.

| Selection | Epoch 1 | Epoch 4 | Change |
|---|---:|---:|---:|
| Random | 51.38% | 69.22% | +17.84 pp |
| Lexical | 52.22% | 70.88% | +18.66 pp |
| Semantic | 52.02% | 68.82% | +16.81 pp |

These epoch-1 values use **block 1 only**. The earlier Lab 07 headline values averaged three selection blocks and must not be substituted into this table. Epoch 2 was not evaluated on the probe.

The improvement comes with four times the cumulative example presentations, assistant target tokens and optimizer updates. It is not a free accuracy gain at an unchanged budget. New epochs also use the predeclared permutation rule; this study evaluates that continuation recipe as a whole.

## Same-development-set learning curves

All epochs below use the same 385 queries, five per intent, and constrained generation. They are not comparisons to the old unrestricted 77-query panel.

| Selection | Epoch 1 | Epoch 2 | Epoch 4 |
|---|---:|---:|---:|
| Random | 54.55% | 64.03% | 70.52% |
| Lexical | 54.68% | 65.45% | 73.12% |
| Semantic | 56.23% | 66.62% | 69.74% |

Mean development accuracy increases for every selection method across these saved endpoints. Epoch 4 was fixed in advance of these continuation results; we did not select whichever checkpoint or split looked best. This does not establish epoch 4 as the global optimum or rule out later overfitting.

## Did training duration change the selection conclusion?

- Lexical minus random: +0.84 pp at epoch 1, +1.66 pp at epoch 4.
- Semantic minus random: +0.64 pp at epoch 1, -0.40 pp at epoch 4.
- Semantic and random therefore exchange order in the seed-averaged probe scores. This is a small, descriptive reversal on one block; it does not establish that semantic selection is generally worse.
- At epoch 4 lexical beats random for both seeds. Semantic versus random differs in sign between seeds. See `seed_contrasts.csv` for the individual results.
- TF-IDF's original block-1 recommendation was lexical coverage and remains aligned with the best observed LoRA method. MiniLM's original recommendation was semantic coverage; its observed epoch-4 regret is 2.05 percentage points relative to lexical coverage. This is one conditional observation, not a reliable ranking of proxy methods.

No population confidence intervals, significance tests or equivalence claims are reported. There is one selection block, two optimizer seeds and repeated evaluation of the same queries. Six models are not six independent subset-selection replications. The probe and development data already informed prior exploration; the official test remains outside this workflow.

## What passed the audit

- Archive CRC, unique member names and safe relative member paths.
- Six completion markers, eighteen endpoint result records, and no saved failure records.
- Uploaded continuation source, embedded parent source and frozen-parent manifest match the released Lab 08 files byte-for-byte.
- Study/config/code fingerprints agree. All 41 frozen parent-file hashes match the original Lab 07 archive. Parent data, manifests and copied epoch-1 results/predictions are byte-identical to that archive.
- Identical recorded T4/CUDA/software lineage: Tesla T4, PyTorch 2.14.1+cu130, Transformers 4.57.6, PEFT 0.18.1, Python 3.13.18.
- Source split has 7,368 reference, 385 development and 2,246 probe rows, with no exact normalized-text overlap. Each selected subset still has 1,232 unique examples, sixteen per intent; no new training examples were added.
- Every model records 77 / 154 / 308 cumulative successful updates at epochs 1 / 2 / 4, with zero skips. Across the six fits, 1,386 additional updates were recorded; cumulative updates total 1,848 including the six original epoch-1 fits.
- Cumulative assistant target tokens are 11,104 / 22,208 / 44,416 per fit. Each epoch's target count, total nonpadding tokens, padded positions and weighted loss sum agree with the cumulative accounting.
- Reparsed and rescored **6,930 development responses**, **13,476 newly generated epoch-4 probe responses**, and **13,476 copied epoch-1 probe responses**. Every constrained response satisfies the canonical schema; all recomputed metrics agree with saved results.
- All twelve newly saved endpoint adapters have distinct byte hashes and 540,672 LoRA parameters with the expected rank and query/value target modules.
- Epoch-2 and epoch-4 optimizer checkpoint containers pass internal CRC checks. Final resumable checkpoints equal their epoch-4 copies byte-for-byte.
- The fixed 16-query smoke replay matches the original predictions. The smoke record reports restored-optimizer update 78 and checkpoint-reload checks; it is separate from the six scientific continuations.
- Three audit tests reject altered parent lineage, changed predictions and modified aggregate scores.

Audit limits: no model inference was replayed here, no `.pt` objects were deserialized in this review, and no independent reconstruction of every optimizer update was performed. Recorded GPU timings and peaks are checked as saved metadata, not independently measured. Raw confidence/logit traces were not saved, so confidence calibration cannot be recovered from response text alone. Exact normalized-text disjointness does not exclude semantic near-duplicates or model pretraining exposure.

## Cost and practicality

Additional recorded training: **36.82 minutes** across the six continuations. The corresponding original epoch-1 training contributed **11.99 minutes**. New recorded endpoint evaluation: **22.34 minutes**, excluding smoke evaluation. Reloading, setup, checkpoint I/O and other overhead add to wall-clock time.

Peak recorded training allocation remained **4.05 GiB**. The 0.5B LoRA recipe is technically feasible on the user's T4; uninterrupted access and quota are separate constraints.

The frozen MiniLM baseline from Lab 07 remains materially stronger on this intent task. Its pretraining, objective and inference differ from generative LoRA, so the accuracy gap is not a controlled claim about architecture or compute efficiency. It does mean we should avoid using more GPU simply to chase an existing inexpensive baseline without a research reason.

## Is the approach viable?

| Meaning of viable | Assessment |
|---|---|
| Learning LLM engineering and building a CV project | Yes: controlled training, adapters, stateful continuation, data lineage, generation constraints, prediction logging and audits are demonstrated. |
| Running small post-training experiments with intermittent T4 access | Yes, with checkpoints and measured budgets; this completed run provides a practical reference. |
| Publishing the present coverage-versus-random comparison as a novel main-conference contribution | Not established. Existing selection/transfer work overlaps, and one continuation block cannot establish generality. |
| Pursuing a changing-label-set confidence correction | Technically plausible with existing adapters, but its distinct contribution and empirical benefit are unverified. These results do not answer it. |

## What to do next

1. Preserve both result ZIPs and a saved copy of the notebook. Do not rerun Lab 07 or 08; this milestone is complete.
2. Do the next work on CPU: finish a closest-work/delta memo for confidence transfer when the allowed-label set changes. Generic confidence distortion and generic label-set calibration transfer are already studied. A new task name alone is insufficient.
3. Specify a concrete correction and its strongest baselines before writing another GPU notebook. Candidate baselines include temperature scaling, pre-mask scores and permitted probability mass; these are existing ideas, not inventions of this project.
4. If a distinct contribution survives the source check, design one small inference-only score-collection pilot on saved adapters. Freeze calibration/evaluation query splits and label configurations. Keep the true label available for the evaluated queries and distinguish realistic prompt-plus-mask changes from a mask-only diagnostic. Use a measured runtime cap; do not promise it will fit an arbitrary quota.
5. Cache score traces once and perform threshold fitting, error analysis and uncertainty calculations on CPU. Stop if strong baselines suffice, the effect depends on an inconsistent prompt/decoder contract, or closest work already answers the question. A larger training sweep is not justified at this stage.

Closest sources already identified (source inspection is not human verification):

- Cook & Song, *LLMs Are Already Confidence-Aware Zero-Shot Classifiers*: https://arxiv.org/html/2611.25289v1 — static-label classifier confidence and trie scoring.
- Parvatikar, *Constrained Decoding Can Reverse Which Inputs Look Uncertain*: https://aclanthology.org/2026.uncertainlp-main.26.pdf — uncertainty readings before/after constraints in a specific constructed setting.
- Tu et al., *An Empirical Study Into What Matters for Calibrating Vision-Language Models*: https://proceedings.mlr.press/v235/tu24a.html — label-set calibration transfer already studied for VLMs; full-paper retrieval was incomplete during the earlier screen.

The proposed candidate is not yet approved as novel. No confidence pilot, new training run or submission was launched in this review.

## What the quota screenshot means

At the screenshot time, Colab reports an exhausted free allowance, no subscription and zero purchased compute units. This does not demonstrate permanent loss of GPU access. Google states that free access and limits vary and does not publish a fixed reset schedule; midnight in India is therefore not a reliable reset boundary. An exact recovery time cannot be inferred from the screenshot.

Official guidance checked 11 December 2026: https://research.google.com/colaboratory/faq.html#resource-limits

The screenshot also shows a notebook save conflict. Save/download the `.ipynb` separately before closing it. That warning is distinct from GPU quota: the delivered ZIP is intact and contains all six completed continuations. Once saved, disconnect the idle GPU runtime and do the next reading/analysis on CPU.

## Reproducing this review

`python audit_continuations.py /path/to/banking77_continuation_results.zip --parent /path/to/banking77_transfer_results.zip --out review_output`

The accompanying package contains the audit script, rejection tests, exact aggregate/per-run tables, paired outcome changes and epoch-level loss accounting. It excludes the two large input archives and model weights; keep the originals. Tests expect those archives in a sibling `upload` directory unless their paths are edited.
