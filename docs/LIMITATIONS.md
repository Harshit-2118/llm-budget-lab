# Limitations and drawbacks

## Experimental limits

- One real task, one 0.5B generative backbone and limited optimizer/selection replications.
- Lab 07 has three subset-selection blocks; Lab 08 continues only block 1. Eighteen fits are not eighteen independent datasets.
- Development and the historical probe informed repeated exploration. Later results are not pristine confirmation. The official BANKING77 test was unused.
- Exact deduplication does not exclude semantic near-duplicates, source-group leakage or pretrained-model contamination.
- The early repeated-versus-unique pilot matches several token/update counts but not all padding, kernel shapes, FLOPs or optimizer trajectories.
- CPU encoders and the LLM differ in architecture, pretraining, objective and adaptation procedure. Their gap does not isolate one causal mechanism.
- The early decoding comparison also changed Transformers/PEFT versions. Eight unrestricted reload outputs per model do not establish full same-environment equivalence.
- More passes improve this recipe but use more compute. Four passes are not established as globally optimal.

## Evaluation limits

Canonical decoding guarantees an allowed format, not a correct intent. Oracle routing sees gold labels and is only an upper bound. Low confidence predicts difficulty imperfectly and does not necessarily predict benefit from another model. Cosine similarities and SVM margins are not calibrated probabilities.

The routing and refresh studies use saved predictions from one reused panel. The original and later standardized gate recipes are different; only matched within-study feature effects support a narrow attribution. The small +0.173 pp result is not an independently validated or statistically significant deployment gain. No inference-speed, energy or throughput claim follows from its call fraction.

All planned policy rows remain in the tables. Highlighting the most favorable fixed policy afterward does not make it a preselected winner. We do not claim equivalence from ties or general failure of all possible routers from negative baseline results.

## Reproducibility limits

The repository replays normalized evidence and includes original metadata, but does not contain original optimizer pickles or pretrained weights. Hash consistency cannot independently reconstruct every GPU update. Recorded runtime and allocated memory are not remeasured deployment performance. The portable replay does not audit all original archive bytes; earlier full-archive audit results are included as historical records.

Notebook code was preserved while outputs and cloud metadata were removed. The resulting notebook hashes differ from the originals; both hashes and the transformation are recorded. Training cells were not all rerun during packaging. Lab 06 lacks a completed pretrained run. The tiny transformer training result is a user console log, not a recovered checkpoint.

## Research and portfolio limits

The project applies established methods; it does not claim a novel selector, a new calibration theorem or a top-conference contribution. Literature inspection was targeted and AI-assisted. Unresolved primary-paper retrieval and pending independent human verification are explicitly recorded. No publication, acceptance, production deployment, measured financial savings or sole unaided authorship should be implied on a CV.

This is a bank-query **intent-routing experiment**, not a system for credit, fraud or customer financial decisions. A production application would additionally need out-of-scope handling, security, monitoring, human escalation, drift testing and a service evaluation. Those are future engineering work, not completed features.
