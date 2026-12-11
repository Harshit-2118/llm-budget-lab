# References and inspection status

Links identify primary sources. This is a reference guide, not a claim that every paper and supplement received full independent human verification.

## Foundations and data

- Vaswani et al., **Attention Is All You Need**: https://arxiv.org/abs/1706.03762 — transformer attention foundation.
- Hu et al., **LoRA: Low-Rank Adaptation of Large Language Models**: https://arxiv.org/abs/2106.09685 — low-rank adaptation.
- Casanueva et al., **Efficient Intent Detection with Dual Sentence Encoders**: https://arxiv.org/abs/2003.04807 — BANKING77 context.
- PolyAI dataset repository: https://github.com/PolyAI-LDN/task-specific-datasets — training data and CC BY 4.0 terms.
- Qwen pinned model: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775
- MiniLM pinned model: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
- Tiny Shakespeare source used by the introductory notebooks: https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare

## Closest work informing stop decisions

- **Compute-Constrained Data Selection**: https://arxiv.org/html/2410.16208v4 — selection plus training budget; targeted sections inspected.
- **Large-Scale Data Selection for Instruction Tuning**: https://arxiv.org/html/2503.01807v1 — representation selection and scaling; targeted sections inspected.
- **Cascade-Aware Training of Language Models**: https://arxiv.org/html/2406.00060v1 — established cascade-aware losses; targeted methods/ablations inspected.
- **Active Testing: Sample-Efficient Model Evaluation**: https://proceedings.mlr.press/v139/kossen21a/kossen21a.pdf — selective evaluation and acquisition bias; targeted sections inspected.
- **Thermometer**: https://arxiv.org/html/2403.08819v2 — learned calibration transfer; targeted methods inspected.
- **An Empirical Study Into What Matters for Calibrating Vision–Language Models**: https://arxiv.org/html/2402.07417v2 — label-set calibration transfer; targeted sections inspected.

Additional candidate overlaps, their retrieval status and limitations are preserved in `docs/history/*closest_work.csv` and the historical reviews. A blocked primary source is an unresolved lead, not proof of novelty. Generic coverage, prefix reuse, permutation consistency, calibration transfer and cascade training were not adopted as project inventions.

Dataset/model licensing pages and GitHub Actions configuration documentation were checked during packaging. No paper PDF is redistributed in this repository.
