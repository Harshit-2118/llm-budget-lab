# MiniLM score recovery and fixed gate comparison

Date: 11 December 2026, India time. Written before recovering fresh MiniLM scores in this follow-up. This is a retrospective exploratory analysis, not a preregistration or an unseen-test evaluation.

Use the original Lab 07 data, manifests, frozen all-MiniLM-L6-v2 encoder (revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41), max length 256, mask-weighted mean pooling and L2 normalization. Use float32 CPU inference, batch 64, and normalized per-intent prototypes from each subset's selected training rows. Verify all nine subsets' 2,631 saved evaluation predictions before scoring gates. Any mismatch stops the run; do not silently substitute predictions.

Recover the full 77-intent cosine similarity vector. Save top score, top-two margin and class-score standard deviation; these are similarity scores, not correctness probabilities. Do not call softmax outputs calibrated confidence.

Restrict LoRA comparisons to block 1, optimizer seeds 17 and 42, fixed epoch 4. Use the 385 development rows for fitting; use the same 2,246 historical probe rows only for evaluating fixed rules. No official test, new labels, LoRA inference or GPU.

Baseline features: cheap predicted labels, cheap-model agreement, log text lengths, TF-IDF maximum decision score and top-two margin. Augmented features add MiniLM maximum cosine score, top-two margin and score standard deviation. TF-IDF is reconstructed exactly and checked against all saved outputs for the three block-1 subsets.

Compare matched pipelines with and without MiniLM scores:

- Ridge signed-benefit regression, alpha 10.
- Three-outcome logistic regression (benefit -1, 0, +1), C 1, expected benefit = P(+1)-P(-1).
- Logistic prediction of MiniLM error, C 1, as a difficulty-only baseline.
- A separate no-LLM switch between MiniLM and TF-IDF, fitted with the same signed-benefit ridge recipe.

Use DictVectorizer and source-fitted StandardScaler(with_mean=False); retain one fixed regularization value per family. This is not a tuned reproduction of published routers. Use positive predicted gain for benefit models. Also evaluate development-score top 10% and top 25% thresholds, frozen before probe evaluation. Error models use these quantile policies. Include direct low-MiniLM-margin routing at development bottom 10% and 25% thresholds. Actual probe call rates may differ. Do not choose the best probe threshold after results.

Report all six LoRA conditions, mean macro-accuracy gain, route fraction, rescued and harmed counts, and paired differences between feature sets. Do not promote a single favorable condition as reliable improvement. Any branch decision requires a useful, consistent gain over the strong cheap baseline; a statistical significance or population claim requires a separate design.

Cache embeddings and scores so later analysis needs no repeated encoder inference. Save file hashes and versions. Tests must reject row misalignment and check that unpurchased/evaluation outcomes do not affect fitted gate predictions. Small gains here support at most a further research-design step, not novelty or a top-tier publication claim.
