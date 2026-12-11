> Historical record, superseded by [the final project report](../PROJECT_REPORT.md). Any proposed next run below describes the decision at that earlier stage, not a current instruction.

# BANKING77 pilot: two-seed review

Reviewed 9 December 2026. Sources: `banking77_budget_seed42.zip` and `banking77_budget_seed17.zip`.

## Result

| Training seed | Repeated small subset | Larger unique subset | Difference, larger minus repeated |
|---|---:|---:|---:|
| 42 | 201/385 (52.21%) | 201/385 (52.21%) | 0.00 percentage points |
| 17 | 202/385 (52.47%) | 201/385 (52.21%) | -0.26 percentage points |
| Mean across training seeds | 52.34% | 52.21% | -0.13 percentage points |

The unchanged-model baseline is 68/385 (17.66%). The current runs show no material aggregate advantage from the larger unique subset. This is not evidence of equivalence: only two training seeds, one selection seed, one split, one task, one model and one budget have been examined. The validation examples repeat across seeds; the mean is not a score on 770 independent examples.

## Integrity checks

Both ZIPs pass archive CRC checks. The report/configuration and individual condition result files agree. The train pool, validation examples, selected subsets, system prompt and presentation schedules are identical across seeds; recorded training configurations differ only by training seed. Every condition records 564,180 non-padding training tokens, 11,104 supervised target tokens, 77 successful updates and zero skipped updates. Saved adapter tensors are finite and each adapter contains 540,672 parameters. Scores were independently recomputed from every saved prediction.

The small subset has 308 unique examples and the larger subset 1,232. Both present 1,232 examples, 16 per intent. The small schedule was adjusted using training sequence lengths: 270 examples appear four times, 19 appear five times and 19 appear three times. This closes a 256-token gap. It is not uniformly four epochs of the small subset.

Padding is recorded separately. Seed 42 has 573,488 padded positions in both conditions. Seed 17 has 573,328 in the repeated condition and 573,488 in the unique condition. Equal non-padding exposure and update counts do not establish identical FLOPs, batch attention shapes, elapsed time or optimizer trajectories.

This audit inspects saved data and weights. It does not establish that reported GPU inference can be reproduced by reloading the full pretrained model.

## Paired outcomes

| Seed | Both correct | Only repeated correct | Only unique correct | Both wrong |
|---|---:|---:|---:|---:|
| 42 | 166 | 35 | 35 | 149 |
| 17 | 172 | 30 | 29 | 154 |

The models differ in which examples they solve even when aggregate accuracy ties. Across all four trained models, 127 validation examples are consistently wrong.

## Output-label failures

| Seed | Repeated: invalid schema/label | Unique: invalid schema/label |
|---|---:|---:|
| 42 | 27 | 30 |
| 17 | 26 | 37 |

All outputs parse as JSON. These failures concern the exact object structure or allowed label vocabulary. Examples include `child_age` for a query labeled `age_limit`, and `google_pay` for one labeled `apple_pay_or_google_pay`. Some are plausible descriptions, but they do not satisfy the classification contract. Other errors are wrong choices among valid labels, such as confusing transfer timing with pending transfers. Do not silently normalize aliases or change the primary exact-match score.

The different invalid-label rates motivate a decoding diagnostic; they do not establish that label generation causes the observed aggregate comparison.

## Next diagnostic, without training

Evaluate the same base model and all four adapters using greedy prefix-trie decoding restricted to the 77 canonical JSON answers. Keep prompts and validation rows fixed. Preserve original exact-match results, and report canonical-decoding accuracy, recoveries from invalid-label cases, regressions on previously correct examples and total changed decisions.

This changes the decoding procedure and can change predictions that were already legal. It is not a globally optimal sequence-likelihood classifier or a direct measurement of semantic understanding. Since the diagnostic was chosen after inspecting validation errors, results remain exploratory development evidence. No official test results should be claimed.

The accompanying notebook automatically loads both archives, checks common inputs, extracts only adapter configuration and safetensor data, checks the first eight unrestricted outputs per model against the archives, and saves every new prediction. Full GPU evaluation remains to be run. If reloaded outputs do not match, stop and investigate the environment before interpreting the diagnostic.

## Research status

The engineering pipeline is functioning. There is no verified novel contribution yet. Repetition, data diversity and token-budgeted SFT selection have existing literature. A defensible paper would require a precise gap, additional selection seeds and budgets, stronger baselines, independent evaluation and a mechanism supported by targeted experiments.
