> Historical record, superseded by [the final project report](../PROJECT_REPORT.md). Any proposed next run below describes the decision at that earlier stage, not a current instruction.

# Lab 07 results review and next decision

Date: 10 December 2026 (India time)
Input: banking77_transfer_results.zip
Source SHA-256: `254c6b825940d7286388eb249cca2ade7f6578fd6ed30276ef7d8eab88208e39`
Status: all 18 saved runs passed the independent data/configuration/prediction audit. No GPU model inference or optimizer-state replay was performed for this review.

## Main result

Coverage selection helped modestly under this fixed single-pass LoRA recipe. Lexical coverage averaged 52.79%, compared with 51.62% for random: **+1.17 pp**. Semantic coverage averaged 52.60%: **+0.98 pp** over random.

The lexical improvement is positive after averaging optimizer seeds in each of the three selection blocks; it is positive in five of six individual block/seed comparisons. Semantic coverage is also positive at the block-average level in all three blocks and in five of six individual comparisons. This is exploratory directional evidence, not proof of a statistically reliable population effect.

## All consumers on the same nine subsets

All values below are macro accuracy on the same 2,246-query historical exploratory probe. For CPU consumers, average over three selection blocks. For LoRA, average the two optimizer seeds within each block, then average blocks equally.

| Selection | TF-IDF + LinearSVC | Frozen MiniLM prototypes | Qwen 0.5B LoRA |
|---|---:|---:|---:|
| Random | 76.36% | 81.60% | 51.62% |
| Lexical | 80.84% | 83.44% | 52.79% |
| Semantic | 80.58% | 84.01% | 52.60% |

These are new length-controlled, variable-core results. They are not the earlier fixed-core 20-random-draw CPU experiment. CPU and LoRA columns differ in model, pretraining, training objective and inference procedure; they are not matched-compute systems. The encoder's pretraining exposure to BANKING77 is unknown.

## LoRA results by selection block

| Block | Random | Lexical coverage | Semantic coverage | Lexical minus random |
|---|---:|---:|---:|---:|
| 1 | 51.38% | 52.22% | 52.02% | +0.84 pp |
| 2 | 51.29% | 53.05% | 52.04% | +1.76 pp |
| 3 | 52.19% | 53.11% | 53.74% | +0.93 pp |

The independent selection randomization unit is a block, conditional on the same candidate pool and evaluation queries. Eighteen fits are not eighteen independent selection blocks. No population confidence interval, p-value, equivalence claim or post-hoc minimum useful effect is reported. The largest difference between the two optimizer seeds on one subset was 2.72 percentage points; the mean absolute difference across nine subsets was 1.31 points.

## Did CPU recommendations fail to transfer?

The TF-IDF consumer chose lexical coverage in blocks 1 and 2 and semantic coverage in block 3. Those were also the highest-scoring LoRA methods after seed averaging in all three blocks. Its observed recommendation regret was zero in all three blocks.

The MiniLM consumer chose semantic coverage in every block. Relative to the best observed LoRA method in each block, regret was 0.20, 1.01 and 0.00 percentage points (mean 0.40 points). These are small observed disagreements, not the clear large transfer failure that might motivate a new mechanism study.

CPU recommendations and LoRA comparisons were measured retrospectively on the same probe. This is not an independent prospective validation of a recommendation policy. Three observations also do not establish that TF-IDF is generally a better proxy than MiniLM; the best observed LoRA method is itself noisy.

## Audit findings

- ZIP CRC and member paths passed; no duplicate archive members or failure files were found.
- Recomputed the input, split, manifest, encoded-data, study and runner fingerprints.
- Independently reconstructed the historical split and all three cores and token-length strata. Reference/development/probe counts are 7,368 / 385 / 2,246, with 9,999 unique normalized texts across them.
- All nine subsets contain 1,232 distinct examples, 16 per intent, retain the shared four-example-per-intent core within each block, and select three additions from each of four strata.
- No exact normalized training/evaluation overlap. This does not rule out semantic near-duplicates.
- Within-block nonpadding-token differences: 0.0411%, 0.0168%, 0.0744%. Every fit used 11,104 assistant target tokens; target masks were checked to exclude prompt tokens. Padded positions and runtime were not exactly matched.
- All 18 fits recorded 77 successful optimizer updates and zero skips: 1,386 successful updates in total.
- Reparsed and rescored **40,428 constrained predictions** and **1,386 unrestricted panel predictions** from raw responses. Primary canonical outputs were all valid; that is expected from the constraint and does not mean they were correct.
- Recomputed all 18 saved CPU prediction records (47,358 query predictions) and all block contrasts/recommendation regrets. They agree with the supplied analysis.
- All 18 adapters have distinct byte hashes. Safe tensor headers contain only LoRA parameters and total 540,672 parameters each; adapter rank/module metadata match the recipe.
- Smoke record reports fresh-adapter no-op, two successful updates, constrained generation and adapter-reload checks. Its identity matches the study GPU/software fingerprint.
- Recorded GPU: Tesla T4; PyTorch 2.14.1+cu130; Transformers 4.57.6; PEFT 0.18.1. Peak recorded training memory: 4.05 GiB.
- Sum of recorded training time: 35.85 minutes. Sum of saved evaluation-session times: 42.32 minutes. These omit some preparation, reload, I/O and interrupted-session costs and are not measured wall-clock duration of the complete study.

Safety and scope: no uploaded Python source was executed and no `.pt` checkpoint was unpickled. Optimizer/RNG checkpoint tensors and model-generated logits were not independently replayed. The byte hashes and saved predictions do not by themselves prove complete model-level reproducibility or reconstruct every measured GPU update. The original CSV hash is recorded provenance; the raw CSV itself was not re-downloaded and verified in this review.

## Error-pattern observation

The confusion CSV shows recurring mistakes between nearby intents, for example card-payment exchange-rate problems versus cash-withdrawal exchange-rate problems, and requesting a refund versus a refund not appearing. These are descriptive patterns across repeated predictions of the same queries, not independent new examples. They justify checking semantic decision boundaries rather than treating output syntax as the remaining bottleneck. They do not establish why the model made the mistakes.

## Research decision

The pre-existing literature screen already ruled out generic coverage selection or proxy-to-LoRA transfer as our novelty claim. This experiment did not uncover a large, consistent new recommendation mismatch. **Close this broad novelty branch for now; do not market the small positive selection result as a top-conference contribution.**

Keep the audited study as an LLM engineering/portfolio asset. It includes data lineage, constrained generation, parameter-efficient training, checkpoint/resume, full predictions and independent result verification. This is a completed experimental milestone even though it is not yet an original paper contribution.

Do not launch another 18-run replication or a larger-model sweep simply to accumulate tables. A future publication study needs a specific distinct mechanism or method and a new source check before substantial compute.

## Concrete next work

**First: package this study and record the decision (completed by this review).** No Colab rerun is needed to correct these results.

**Next engineering diagnostic, if continuing this task:** inspect training adequacy with six continuations, rather than another full grid. Use only the three already-fixed block-1 subsets and both optimizer seeds; keep block 1 fixed instead of choosing it by outcome. Resume the existing trusted epoch-1 adapter/optimizer/scaler state and continue to epoch 4, saving epoch-2 and epoch-4 checkpoints. Keep the existing learning rate and other recipe settings fixed; shuffle each new epoch with a predetermined seed rule shared across methods. Select/check behavior on the 385-query development split; examine the exploratory probe only at the fixed epoch-4 endpoint. Log cumulative processed/target/padded tokens and include the earlier epoch-1 cost.

This asks whether the low one-pass LoRA accuracy changes with more optimization and whether the method ordering survives it. It is an engineering diagnostic, not an established new research gap. The large gap to frozen MiniLM alone does not prove undertraining. Each continuation would add 231 updates (three passes) if the recipe and data are unchanged; compare methods at equal epoch endpoints, not epoch 1 of one method against epoch 4 of another. No state should be loaded from an untrusted source.

An epoch-4 comparison with the same existing probe remains adaptive/exploratory. If we instead want the best tuned model, reserve an explicit equal tuning budget per method and a separate evaluation protocol; this six-continuation screen is not that claim.

**Publication track:** independently establish a sharper question before spending more GPU time on a paper. We should not rename this result into a novel method. The six-continuation screen has not been built or run in this review; no new training was launched.

## Files accompanying this review

- `audit_results.py`: standalone standard-library audit CLI. Run `python audit_results.py /path/to/banking77_transfer_results.zip --out review_output`.
- `audit.json`: machine-readable findings, provenance, limits and contrasts.
- `all_runs.csv`, `cpu_scores.csv`, `paired_runs.csv`, `recommendation_regret.csv`: recalculated tables.
- `per_intent.csv`, `confusions.csv`: descriptive error breakdowns; repeated runs are not independent queries.
- `test_audit.py`, `audit_tests.txt`: checks that changed manifests, changed predictions and missing runs are rejected. Tests assume the archive is at `../upload/banking77_transfer_results.zip` relative to the unpacked audit directory, unless the ARCHIVE path is edited.

The input archive and base-model weights are not duplicated in the audit package. The uploaded original contains the adapters and checkpoints needed for the proposed continuation.
