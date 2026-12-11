# LLM Budget Lab

**Reproducible small-model adaptation under a limited GPU budget.**

An end-to-end LLM engineering project: start with character language models, fine-tune a 0.5B instruction model with LoRA, compare data-selection policies, resume training from saved state, and test whether a generative fallback adds value over strong CPU classifiers.

**Status:** completed exploratory portfolio study. Main results can be recalculated locally from included predictions. This is not a published paper, a state-of-the-art benchmark claim, or a production banking system.

## What this project demonstrates

- **Parameter-efficient training:** Qwen2.5-0.5B-Instruct, rank-8 query/value LoRA, 540,672 trainable parameters.
- **Controlled experiments:** 18 one-pass fits across 3 selectors × 3 selection blocks × 2 optimizer seeds, followed by 6 stateful continuations of existing models.
- **Reproducibility:** model revisions, split/subset hashes, prediction-level evidence, checkpoint lineage and optimizer-update accounting.
- **Evaluation discipline:** canonical JSON decoding, independent CPU controls, paired error analysis, and explicit limits on reused development evidence.
- **Resource awareness:** original training ran on a Tesla T4; recorded peak training allocation was about 4.05 GiB.

## Results that changed the project

All BANKING77 figures below use the training-derived historical exploratory probe, **not the official test split**.

| Block-1 LoRA selection | One pass | Four passes | Change |
|---|---:|---:|---:|
| Random | 51.38% | 69.22% | +17.84 pp |
| Lexical coverage | 52.22% | 70.88% | +18.66 pp |
| Semantic coverage | 52.02% | 68.82% | +16.81 pp |

These are macro accuracies averaged over two optimizer seeds on the same 2,246-query probe. Four passes use four times the cumulative training exposure. The one-pass results averaged over all three blocks are a separate comparison in the [project report](docs/PROJECT_REPORT.md).

![Development learning curves and fixed probe endpoints](assets/continuation_results.png)

Strong CPU controls changed the interpretation. Frozen MiniLM prototypes reached 81.60–84.01% across selection policies in the three-block study. Those systems differ in architecture and pretraining; this is not a matched-compute architecture comparison. It is a reason to include inexpensive alternatives before spending more GPU.

The final MiniLM-confidence gate gained only **+0.17 pp** while calling LoRA on about **7.06%** of queries. An earlier cheap-only switch gained **+0.33 pp** without LLM calls. These exploratory averages do not support another cascade-training sweep. The project ends with an evidence-based stop decision.

## Verify the results — no GPU or downloads

With Python 3.12 or 3.13, from the repository root:

```bash
python scripts/verify_release.py
python scripts/reproduce_results.py
python -m unittest discover -s tests -v
```

The replay checks **40,428 Lab 07 probe predictions**, **6,930 Lab 08 development predictions**, **13,476 new epoch-4 probe predictions**, and **108 recorded routing policies**. It writes `reproduced/headline_results.json`. This is evidence replay; it does not rerun a transformer or reconstruct optimizer updates.

## Read the project

| If you want… | Start here |
|---|---|
| The complete experiment story and results | [Project report](docs/PROJECT_REPORT.md) |
| Every important choice, reason and trade-off | [Decision log](docs/DECISIONS.md) |
| The theory behind the code | [Theory notes](docs/THEORY.md) |
| Exact commands and reproducibility levels | [Reproduction guide](docs/REPRODUCTION.md) |
| Notebook order and completion status | [Notebook guide](docs/NOTEBOOKS.md) |
| Drawbacks and unsupported claims | [Limitations](docs/LIMITATIONS.md) |
| Observed failures and fixes | [Troubleshooting](docs/TROUBLESHOOTING.md) |
| A scoped, unimplemented v2 plan | [V2 roadmap](docs/V2_ROADMAP.md) |
| Honest CV bullets and interview preparation | [Portfolio guide](docs/CV_AND_INTERVIEW.md) |

## Repository map

- `notebooks/`: eight archived learning/experiment notebooks, with cloud metadata and outputs removed.
- `src/training/`: original Lab 07/08 runners and frozen lineage configuration.
- `src/analysis/`: CPU diagnostic and confidence-analysis implementations.
- `evidence/`: normalized prediction records, metadata, provenance and archived routing decisions.
- `results/`: per-run tables and derived analysis summaries.
- `scripts/`: dependency-free evidence replay, public training-text restoration and release verification.
- `tests/`: metric, evidence, tamper-rejection and packaging tests.
- `docs/history/`: clearly marked historical reviews, including rejected research directions.

Model weights, optimizer pickles, private Drive content and large embedding caches are excluded. The [reproduction guide](docs/REPRODUCTION.md) explains what can be rebuilt without the original archives. No live repository, release badge or external publication is implied by this packaged snapshot.

## Attribution

BANKING77 is by Casanueva et al. / PolyAI and is licensed CC BY 4.0. Qwen and MiniLM retain their upstream model licenses. Project code is MIT; dataset-derived evidence retains applicable dataset terms. See [third-party notices](THIRD_PARTY_NOTICES.md), [references](docs/REFERENCES.md) and the [AI assistance statement](docs/AI_ASSISTANCE.md).
