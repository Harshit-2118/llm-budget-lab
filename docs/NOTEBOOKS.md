# Notebook guide

Notebook code cell bodies are preserved from the archived versions. Outputs, execution counts and cloud metadata were removed; an archive-status banner was added. See `evidence/notebook_provenance.json` for original and packaged hashes.

| Notebook | Purpose | Evidence status |
|---|---|---|
| `lab01_train_your_first_lm.ipynb` | Character bigram and training loop | User console results; educational baseline |
| `lab02_context_experiment.ipynb` | Controlled 1-versus-8-character context | User console results; educational comparison |
| `lab03_lora_finetuning_t4.ipynb` | Synthetic support routing and LoRA | Three unique seed reports archived; prompting extras partly console-only |
| `lab04_banking77_token_budget.ipynb` | Repetition versus unique examples under controlled exposure | Two seed archives reviewed; prediction evidence included |
| `lab05_label_decoding_check.ipynb` | Canonical label-trie diagnostic | Completed diagnostic; version-drift caveat |
| `lab06_banking77_adapter_allocation.ipynb` | Prepared alternative allocation recipe | No completed pretrained result archived; do not count it as an executed ablation |
| `lab07_banking77_selector_transfer.ipynb` | Three selectors × three blocks × two optimizer seeds | All 18 completed fits audited |
| `lab08_banking77_six_continuations.ipynb` | Resume six original models from epoch 1 to 4 | All six completed; original trusted checkpoint lineage required |

An intermediate causal-attention and small-transformer exercise was conducted in conversation. The compact attention diagnostic is reconstructed in `examples/causal_attention_demo.py`; the original small-transformer training notebook was not recovered. Its logged loss is clearly marked user-reported.

## Read versus execute

For understanding the project, read the report and inspect the notebooks without running GPU cells. For evidence verification, use the default standard-library scripts. For a learning exercise, Labs 01/02 can run on CPU with PyTorch and an initial public-text download.

Labs 03–08 have historical dependency and resource assumptions. Their notebook-specific instructions are part of the archive and may include Drive mounting or downloading results. Do not run every notebook in one mutable environment. The completed results do not need a rerun to improve this portfolio.

Lab 08 is intentionally strict about the exact original parent archive. It will reject newly generated or derived analysis inputs. If you do not possess the trusted original checkpoints, use evidence replay instead. A generic continuation framework is a proposed v2 feature.
