# V2 roadmap — proposed, not implemented

V1 is a finished engineering study. V2 should not mean another accuracy sweep with a different name. The priorities below are optional extensions with explicit evidence gates.

| Priority | Proposed advancement | Why it matters | Evidence required before claiming success |
|---|---|---|---|
| 1 | Unified typed configuration and fresh-run lineage | Current exact continuation is tied to a historical manifest | Fresh-process restore tests, equivalent unbroken/resumed traces within a declared tolerance |
| 1 | Versioned data restoration and source-group splits | Protect against semantic/source overlap beyond text deduplication | Auditable grouping rules and a reserved evaluation protocol |
| 1 | Strong cheap-only baselines with fair tuning budgets | Avoid engineering an LLM improvement over an unnecessarily weak control | Equal selection/tuning access and independently evaluated alternatives |
| 2 | Compact reusable score cache and batch evaluator | Reduce repeated evaluation cost | Correctness replay plus measured wall time and memory, including setup |
| 2 | Evaluate abstention for the [CPU demo](CPU_DEMO.md) on out-of-scope examples | Makes behavior inspectable beyond static tables | Explicit abstention protocol, unseen queries and failure documentation |
| 2 | Broader tasks and model families | Check whether findings survive beyond BANKING77 | Predefined tasks, multiple independent subsets and total-budget accounting |
| Research gate | A distinct residual-training or selection rule | Could target errors a strong cheap model cannot solve | A method-level difference from existing work, strong baselines and independent confirmation |

## Candidate research question, still unapproved

Can low-budget LoRA training add corrections to a stronger cheap encoder that can be identified *before* invoking the LLM? The remaining challenge is learnable residual value, not merely maximizing standalone LLM accuracy.

Cascade-aware training, hard-example mining, gain prediction, calibration transfer and active evaluation already exist. Using a smaller model or replacing an intent dataset does not establish novelty. A possible rule would need a precise objective and acquisition policy, source-only supervision, and a reason it differs from those methods. No such rule is established in v1.

Before training, write the method in pseudocode, inspect the closest primary methods and specify a falsifiable advantage. Candidate selection must use cross-fitted cheap-model errors rather than overly optimistic in-sample predictions. Compare against uniform sampling and class/length-matched hard-example sampling; account for scoring overhead. Do not use the historical probe to tune the next method and then call it independent evidence.

## Suggested stop rules

Stop if a faithful existing baseline explains the gain, a stronger cheap-only policy is sufficient, improvement disappears under fixed total budgets, or results depend on an inconsistent prompt/decoder contract. Stop if the new method cannot be stated separately from its dataset and model names. A negative result can close a branch without making the engineering work unsuccessful.

## What remains deliberately unclaimed

No v2 accuracy, serving latency, cost saving, calibration guarantee, broad generalization result or publication outcome has been measured. GitHub issues can be created from the table after publication; none should be marked implemented based on this roadmap alone.
