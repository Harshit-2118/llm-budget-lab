# Presenting the project on a CV

Suggested title: **LLM Budget Lab — Reproducible LoRA Fine-Tuning and Evaluation**

Use two or three bullets that reflect work you can explain:

- Built an AI-assisted PyTorch/PEFT experimentation pipeline for Qwen2.5-0.5B intent classification; evaluated 18 T4 LoRA fits and six stateful continuations with pinned model revisions and auditable subset manifests.
- Improved the fixed block-1 lexical model's probe macro accuracy from 52.22% to 70.88% by continuing training from one to four passes; recorded about 4.05 GiB peak training allocation and reported the added compute cost.
- Implemented constrained JSON decoding, TF-IDF and frozen MiniLM controls, prediction-level audits and CPU routing diagnostics; packaged a dependency-free replay of 40,428 primary predictions and 108 archived routing policies.

The lexical before/after result is one declared recipe on a reused exploratory probe. Do not describe it as a new algorithm, official test score, production deployment or generalized improvement. “18 fits and six continuations” is accurate; “24 independent models/experiments” obscures that the continuations reuse existing models.

## What an interviewer should be able to inspect

The README gives the result and trade-off. The theory notes explain the method. The decision log explains why the project changed direction. The replay script makes the evidence inspectable without a GPU. Negative findings are part of the engineering judgment, not something to hide.

## Questions to practice

1. How does LoRA reduce trainable state while keeping backbone computation?
2. Why can canonical output validity be 100% while accuracy is low?
3. What changes between a weight-only warm start and exact continuation?
4. Why did you run a cheap encoder and linear baseline?
5. How did you control subset length and class balance?
6. Why are macro and micro accuracy different here?
7. Why is an oracle routing gap not a deployable gain?
8. Why did you stop this research branch?

Answer the last question directly: strong controls, small selector effects and unsuccessful gate diagnostics did not establish a distinct research contribution. The project demonstrates disciplined evaluation rather than a paper acceptance.

Do not list skills you cannot explain or imply all work was performed without assistance. Read the AI assistance statement and review the code before linking the project from a CV.
