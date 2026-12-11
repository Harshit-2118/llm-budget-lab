# Theory used in this project

Each idea below explains an implementation or decision in the repository. These are established concepts applied in an engineering study, not theories invented by this project.

## 1. Autoregressive language modeling

A language model factorizes a sequence probability:

$$p(x_1,\ldots,x_T)=\prod_{t=1}^T p(x_t\mid x_{<t}).$$

The first bigram model approximates the context with one character. The next feed-forward experiment uses up to eight characters. These are deliberately restricted models, useful for seeing the training loop before using a pretrained LLM.

The context experiment holds architecture dimensions and target positions fixed. Padding unused context slots keeps the parameter count equal, although fewer parameters may be effectively exercised by the short-context condition. “Same parameters” therefore does not mean identical effective computation or information.

## 2. Cross-entropy, softmax and backpropagation

Logits $z_j$ become probabilities through softmax. For correct token $y$:

$$p_j=\frac{e^{z_j}}{\sum_k e^{z_k}},\qquad \mathcal L=-\log p_y.$$

Backpropagation applies the chain rule through the computation graph to obtain parameter gradients. PyTorch autograd handles this differentiation; an optimizer uses those gradients to update parameters. Gradient accumulation combines multiple microbatches before an optimizer step. A full checkpoint needs more than weights because optimizer moments, scaler and random state affect subsequent updates.

A uniform predictor over $V$ characters has loss $\log V$. Lower validation loss means better average held-out next-token prediction, not necessarily fluent text or instruction-following ability. Training and validation losses must use compatible evaluation protocols to be compared meaningfully.

## 3. Data splits and leakage

Training examples update weights. Development examples guide decisions. A final test should be reserved for independent assessment. Repeatedly using a probe to choose experiments makes later results exploratory even if its text never enters gradient updates.

Normalized-text deduplication protects against exact text overlap. It does not remove paraphrases, identify every semantic near-duplicate or prove that a pretrained model never encountered the data. Splitting by meaningful source groups is a possible v2 improvement, not something claimed as completed.

## 4. Scaled dot-product and causal attention

For query, key and value matrices:

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}(QK^\top/\sqrt{d}+M)V.$$

The scale controls the size of dot products. A causal mask $M$ sets scores for future positions to negative infinity before softmax, making their probability zero. Without that mask, earlier positions can use future input, invalidating a causal next-token model.

The [small diagnostic](../examples/causal_attention_demo.py) changes only the final position and compares earlier outputs. Masked outputs should remain unchanged; unmasked outputs should change. This is a causality check, not a benchmark of learned reasoning. Positional information and transformer residual/normalization components are also needed for a useful sequence model; attention alone is not the whole transformer.

## 5. Teacher forcing and assistant-only supervision

During supervised fine-tuning, the model sees the prompt and the known preceding answer tokens. Loss is computed for the assistant answer, while prompt positions have label `-100` so the loss ignores them. This avoids spending the supervised objective on copying the prompt, but prompt tokens still require forward computation and influence gradients through attention.

In the BANKING77 pilot, prompts account for about 98% of sequence tokens. Only counting answer tokens would dramatically underdescribe actual processed work. Learning tokens and computing tokens are different quantities.

## 6. LoRA and adapter allocation

LoRA freezes a pretrained matrix and learns a low-rank update:

$$W=W_0+\frac{\alpha}{r}BA.$$

The implemented recipe uses rank $r=8$, $\alpha=16$, and query/value attention projections. It adds 540,672 trainable parameters. Parameter efficiency reduces trainable-state storage; it does not automatically remove the forward cost of the frozen backbone.

An all-linear rank-one alternative was prepared with about 549,888 trainable parameters. It changes both placement and rank, so even a completed comparison would concern the allocation recipe rather than an isolated placement effect. No completed pretrained Lab 06 result was archived; this remains an unexecuted diagnostic.

## 7. Nonpadding, padded and target-token budgets

Nonpadding tokens measure actual token content presented. Padded positions describe batch padding. Target tokens count supervised answer positions. Optimizer updates describe how often weights change. FLOPs and wall-clock costs also depend on batch shapes, attention lengths, kernels, selection overhead, loading and evaluation.

Matching nonpadding and target tokens is useful control, but insufficient to claim identical compute. The early repeated subset schedule was adjusted by token lengths; it was not exactly four uniform epochs. Lab 08's four full passes are a different protocol.

## 8. TF-IDF and linear classification

TF-IDF weights lexical features using within-document counts and how widely terms occur across training documents. Word and character n-grams capture complementary patterns. LinearSVC learns decision boundaries in that sparse feature space.

Features are fitted on the selected training subset. Evaluation text is transformed with that frozen vectorizer. A decision score or top-two SVM margin is not a calibrated probability that the label is correct.

## 9. Frozen embeddings and intent prototypes

MiniLM produces contextual token representations. Mask-weighted mean pooling and L2 normalization produce a query vector. A class prototype is the mean of selected training vectors for that intent, normalized again. Prediction chooses the prototype with maximum cosine similarity.

The top similarity, top-two gap and score dispersion can indicate ambiguity. They are not inherently correctness probabilities. Prototype construction uses selected training rows; embedding an evaluation query is inference, not fitting.

## 10. Greedy coverage selection

Coverage selectors prefer examples that represent parts of a candidate pool not already well covered. A facility-location-style objective can be written as:

$$F(S)=\sum_{i\in R}\max_{j\in S}\mathrm{sim}(i,j).$$

A greedy rule adds an example with large marginal coverage gain. Lexical and semantic similarities create different notions of representative data. Our actual selection also retains cores, classes and token-length strata. Candidate labels are available, so this is not an annotation-saving active-learning claim.

Submodular selection has longstanding prior art. A familiar greedy selector working on a new dataset is not, by itself, an original algorithm. The project studied its downstream utility and found only modest selector effects.

## 11. Canonical decoding and probability normalization

A trie represents the permitted token strings for the 77 exact JSON answers. At each prefix, decoding masks tokens that cannot extend a legal answer. This guarantees the output contract when implemented correctly, but does not guarantee that the selected intent is right.

If allowed token set $A_t$ has original mass $Z_t=\sum_{v\in A_t}p_t(v)$, local masking gives $q_t(v)=p_t(v)/Z_t$. Along the same complete path:

$$\log p(y\mid x)=\sum_t\log q_t(y_t)+\sum_t\log Z_t.$$

Restoring those normalizers recovers existing sequence likelihood. It does not establish calibrated correctness. Local trie probabilities also differ in general from globally conditioning on complete legal strings. The included CPU algebra check demonstrates that distinction on constructed examples.

## 12. Macro accuracy, pairing and replication

Micro accuracy averages queries; macro accuracy averages per-intent accuracies. The probe has unequal intent counts, so macro is the primary measure. A “percentage-point” change is an absolute difference between percentages, not a relative percent increase.

Comparing models on the same queries allows paired counts: both right, only A right, only B right, both wrong. A tie in aggregate accuracy does not mean identical predictions or statistical equivalence.

Selection blocks and optimizer seeds capture different variation. Eighteen fits contain only three selection blocks. Twenty replay query seeds do not create twenty new datasets. The project avoids population confidence or equivalence claims unsupported by that design.

## 13. Calibration, discrimination and useful routing

A confidence score is calibrated when cases assigned a probability are correct at about that frequency under the relevant distribution. Discrimination concerns ranking correct versus incorrect cases. A useful router needs expected benefit from switching models, which differs from either confidence or difficulty.

Define signed benefit $g(x)=1[\mathrm{LoRA\ correct}]-1[\mathrm{cheap\ correct}]$. A gate should predict $E[g(x)\mid\text{available cheap features}]$, accounting for call cost. A hard case both models miss has benefit zero. Switching can cause harm when the cheap model is right and the fallback is wrong.

An oracle chooser knows gold labels and measures potential complementary value. It cannot be deployed. Learned gates, source-only thresholds, cheap-only alternatives and total costs are needed to show usable value. The observed oracle gap did not translate into a compelling cascade here.
