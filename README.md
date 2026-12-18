# LLM Budget Lab

[![Verify archived evidence](https://github.com/Harshit-2118/llm-budget-lab/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/Harshit-2118/llm-budget-lab/actions/workflows/verify.yml)

**Should a banking intent classifier call an LLM for hard queries?** On 2,246 exploratory BANKING77 queries, frozen MiniLM beat fine-tuned Qwen across all three sampling methods in block 1. Routing low-confidence queries to Qwen improved macro accuracy by just **0.17 percentage points** on average, so I stopped the training sweep.

[Run the CPU demo](docs/CPU_DEMO.md) · [Inspect the architecture](docs/ARCHITECTURE.md) · [Reproduce the results](docs/REPRODUCTION.md) · [Read the decision log](docs/DECISIONS.md)

## What does the accuracy gain cost on CPU?

On the lexical subset, MiniLM improved macro accuracy from **81.01% to 84.04%** over TF-IDF. Median single-query latency rose from **0.71 ms to 11.31 ms** on the same CPU. The [benchmark and raw measurements](docs/CPU_DEMO.md#cpu-benchmark) cover three fresh processes per model.

Could TF-IDF decline uncertain requests instead? A [margin experiment](docs/ABSTENTION.md) retained 76.27% of banking queries with 91.01% accuracy among those accepted. It also assigned banking labels to five of twelve unrelated requests. The demo keeps showing all predictions so these failures remain visible.

## Same examples, different classifiers

Each row uses one block 1 subset of 1,232 training examples and the same 2,246 exploratory queries. Scores are macro accuracy across 77 intents. LoRA and routing results average two optimizer seeds. The last column shows the share of queries sent to LoRA under the routing policy.

| Selection | MiniLM | LoRA, 4 passes | MiniLM with LoRA fallback | LoRA calls |
|---|---:|---:|---:|---:|
| Random | 82.85% | 69.22% | 83.07% | 7.21% |
| Lexical coverage | 84.04% | 70.88% | 84.24% | 7.21% |
| Semantic coverage | 84.15% | 68.82% | 84.26% | 6.77% |

Each row uses a routing threshold set on a separate development split. On average the router called Qwen for **7.06%** of probe queries. The probe came from the training set and was reused across experiments. The official test split remains untouched.

### Which errors did Qwen fix?

On the lexical subset, the models disagreed in both directions. The [saved predictions](evidence/lab08/predictions/) show how often a four-epoch Qwen model corrected a [MiniLM](evidence/cpu_predictions/b1_lexical.json) mistake, and vice versa.

| Qwen optimizer seed | Only Qwen correct | Only MiniLM correct |
| --- | ---: | ---: |
| 17 | 107 | 420 |
| 42 | 114 | 404 |

Each row covers the same 2,246 queries. A useful router would have to identify the first group before calling Qwen while avoiding the second. These counts describe the probe and do not measure serving cost or latency.

## Try a prediction on CPU

In a Python 3.12 or 3.13 environment, run these commands from the repository root.

```bash
python -m pip install -r configs/requirements-analysis.txt
python scripts/cpu_demo.py --fetch --verify "How do I activate my card?"
```

This downloads the public training CSV and fits a separate TF-IDF/SVM baseline locally. Expect `activate_my_card` first and 2,631 predictions matching the archive. See the [demo guide](docs/CPU_DEMO.md) for Windows commands, offline use and two failure cases.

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

Across all three selection blocks, the CPU controls showed a similar pattern. Frozen MiniLM prototypes reached 81.60–84.01% across selection policies in the three-block study. Those systems differ in architecture and pretraining; this is not a matched-compute architecture comparison. It is a reason to include inexpensive alternatives before spending more GPU.

The final MiniLM-confidence gate gained only **+0.17 pp** while calling LoRA on about **7.06%** of queries. An earlier CPU-only switch gained **+0.33 pp** without LLM calls. The two recipes used different feature scaling, so their gains are not a controlled head-to-head comparison. These exploratory averages do not support another cascade-training sweep. The project ends with an evidence-based stop decision.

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
- `scripts/`: CPU demo, dependency-free evidence replay, public training-text restoration and release verification.
- `tests/`: metric, evidence, tamper-rejection and packaging tests.
- `docs/history/`: clearly marked historical reviews, including rejected research directions.

Model weights, optimizer pickles, private Drive content and large embedding caches are excluded. The [reproduction guide](docs/REPRODUCTION.md) explains what can be rebuilt without the original archives. See the [validation record](docs/RELEASE_VALIDATION.md) for the original commit and CI results.

## Attribution

BANKING77 is by Casanueva et al. / PolyAI and is licensed CC BY 4.0. Qwen and MiniLM retain their upstream model licenses. Project code is MIT; dataset-derived evidence retains applicable dataset terms. See [third-party notices](THIRD_PARTY_NOTICES.md) and [references](docs/REFERENCES.md).
