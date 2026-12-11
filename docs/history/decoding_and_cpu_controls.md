> Historical record, superseded by [the final project report](../PROJECT_REPORT.md). Any proposed next run below describes the decision at that earlier stage, not a current instruction.

# BANKING77: decoding diagnostic and CPU controls

## Decision

Investigate the LLM adaptation recipe before spending more GPU time repeating the same data-size comparison. The saved adapters gain modestly from canonical-label decoding, and neither data condition wins materially across the two seeds. Independent CPU controls using the same selected examples show larger gains from additional unique examples. These controls do not prove the bottleneck, but they make a broad conclusion about repetition unsupported.

All numbers below use the same 385 development validation examples; the official test remains untouched. This is an exploratory pilot, not a verified novel research contribution.

## Uploaded diagnostic: verified results

| Model | Original unrestricted correct | Canonical-label decoder correct | Net gain |
|---|---:|---:|---:|
| Unchanged Qwen 0.5B | 68/385 (17.66%) | 87/385 (22.60%) | 19 |
| Seed 42, repeated small | 201/385 (52.21%) | 210/385 (54.55%) | 9 |
| Seed 42, larger unique | 201/385 (52.21%) | 210/385 (54.55%) | 9 |
| Seed 17, repeated small | 202/385 (52.47%) | 211/385 (54.81%) | 9 |
| Seed 17, larger unique | 201/385 (52.21%) | 214/385 (55.58%) | 13 |

Mean canonical-decoding accuracies across the two training seeds: repeated 54.68%, larger unique 55.06%, a difference of 0.39 percentage points. Two training seeds do not establish equivalence or a general data-selection effect.

All four adapters' gains come from previously invalid-label cases; none of their previously correct predictions regressed. The base model has 21 recoveries and two regressions, a net gain of 19. Restricting the label vocabulary does not close most of the remaining gap.

Paired outcomes after canonical decoding:

| Seed | Both correct | Only repeated correct | Only unique correct | Both wrong |
|---|---:|---:|---:|---:|
| 42 | 176 | 34 | 34 | 141 |
| 17 | 183 | 28 | 31 | 143 |

Archive CRCs, source ZIP fingerprints, preserved original predictions, adapter bytes, targets and new scores were checked. Every constrained answer is valid canonical JSON. Every comparison counter was recomputed.

## Environment limitation

Training archives record Transformers 4.57.6 and PEFT 0.18.1. The decoding run records Transformers 5.24.1 and PEFT 0.22.0. PyTorch is 2.14.1+cu130 in both. The decoding script contains mandatory first-eight unrestricted-output sanity checks before evaluation and completed successfully, but it does not save a full unrestricted re-evaluation under the new environment. Therefore the free-to-constrained comparison has a software-version change as a possible additional factor; do not present it as an isolated causal decoding experiment. Comparisons between the two data conditions within the uploaded diagnostic use the same recorded inference environment.

The previous installation instructions allowed imported package versions to differ from pinned installations if a restart was skipped. The next notebook requires a restart after installation and asserts imported versions before GPU execution.

## CPU controls actually run during this review

| Method | Small subset: 308 unique | Larger subset: 1232 unique |
|---|---:|---:|
| TF-IDF word/character features + LinearSVC | 217/385 (56.36%) | 288/385 (74.81%) |
| Frozen MiniLM embeddings + class prototypes | 286/385 (74.29%) | 319/385 (82.86%) |

The classifiers used the exact selected training subsets, with all 77 classes represented, and the exact saved validation texts. No validation hyperparameter search was conducted. TF-IDF features and the linear classifier are fit on each selected subset alone. MiniLM is frozen; prototypes use only the selected training embeddings for each intent. Encoding validation inputs is inference, not fitting. Saved JSON files contain every prediction and the source archive hash.

These methods are not token-budget-matched to LoRA. Architectures, pretraining, representations, trainable parameter counts and optimization procedures differ; potential pretraining contamination is not ruled out. They are sanity-check baselines, not proof that an encoder generally outperforms an LLM. They show that additional examples help these particular methods on these particular selected subsets and motivate inspecting the LLM recipe.

The frozen encoder processed 1,617 unique texts with no 256-token truncations. The encoder revision and pooling/prototype procedure are recorded in the accompanying bundle. No GPU was used for these CPU controls.

## Next targeted experiment

Compare the existing query/value-only LoRA allocation (rank 8, alpha 16, 540,672 trainable parameters) with an all-transformer-linear allocation (rank 1, alpha 2, 549,888 parameters). This is a 1.70% increase in trainable count; alpha/r remains 2. Both placement and rank change, so this is an allocation-recipe comparison, not an isolated placement effect. Optimizer trajectories and FLOPs need not be identical.

Keep model revision, prompt, examples, presentation schedules, learning rate, token budgets and fixed-endpoint evaluation unchanged. Run both small-repeat and larger-unique schedules with training seed 42. Use the original unrestricted decoder to compare against the original seed-42 unrestricted scores, not against the changed-version constrained results.

The clean notebook recreates preparation, saves executable source and predictions, and checks package versions. The new adapter count was verified against the actual Qwen configuration using meta tensors. Its training/evaluation flow was smoke-tested with a tiny CPU model. Full pretrained T4 training remains to be run.

This is an exploratory diagnostic. A publication would still need a literature-verified question, broader tasks/models/budgets, additional selection seeds, strong baselines and an independent final evaluation. Current observations do not establish that repetition is better, that data diversity is ineffective, or that adapter allocation explains the observed behavior.

## References

- BANKING77: https://arxiv.org/abs/2003.04807
- Frozen encoder: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Supported all-linear LoRA targeting: https://huggingface.co/docs/peft/v0.18.0/package_reference/lora
