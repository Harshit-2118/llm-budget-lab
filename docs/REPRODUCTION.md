# Reproduction guide

## Level 1: verify the packaged evidence

Requirements: Python 3.12 or 3.13. No pip install, network, credentials, model download, original archive or GPU.

```bash
python scripts/verify_release.py
python scripts/reproduce_results.py
python -m unittest discover -s tests -v
```

`verify_release.py` verifies committed file hashes and basic notebook/JSON structure. `reproduce_results.py` reparses canonical outputs, checks query alignment and split disjointness, recalculates LoRA and CPU metrics, checks optimizer-update metadata and replays 108 recorded routing decisions. It also reparses synthetic pilot answers and recalculates their metrics. Generated files go to ignored `reproduced/`.

This demonstrates consistency of the included normalized evidence. It does not prove that a transformer would regenerate every output, that a saved optimizer state is correct, or that every GPU timing can be recreated.

To classify new queries and check one CPU model against all 2,631 saved labels, use the [CPU demo](CPU_DEMO.md). It has separate dependencies and leaves the evidence unchanged.

## Level 2: rerun CPU analyses from public training text

Install analysis dependencies in a separate environment:

```bash
python -m pip install -r configs/requirements-analysis.txt
python scripts/restore_public_text.py --fetch
python src/analysis/analyse_residuals.py --parent local_data/transfer_analysis_inputs.zip --continuation local_data/continuation_analysis_inputs.zip --out reproduced/residuals
python src/analysis/cpu_margin_followup.py --parent local_data/transfer_analysis_inputs.zip --continuation local_data/continuation_analysis_inputs.zip --out reproduced/margins
python src/analysis/router_refresh_replay.py --parent local_data/transfer_analysis_inputs.zip --continuation local_data/continuation_analysis_inputs.zip --out reproduced/refresh --repeats 20
python src/analysis/checkpoint_history_replay.py --parent local_data/transfer_analysis_inputs.zip --continuation local_data/continuation_analysis_inputs.zip --out reproduced/history
```

The restore script downloads only the original public **training** CSV and requires its recorded SHA-256. It reconstructs the text by normalized row hash and exports analysis-only inputs. Those ZIPs have different identities from the original GPU archives and contain no model state. Do not pass them to the frozen Lab 08 training runner.

If the upstream training file changes, the checksum check stops. You can provide the original CSV instead with `--csv /path/to/train.csv`. The original CSV fingerprint is `b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b`.

## Level 3: recover MiniLM scores afresh

Install a CPU PyTorch build appropriate to your platform, then `configs/requirements-encoder.txt`. The observed CPU run used torch 2.15.0+cpu, Transformers 4.57.6 and tokenizers 0.22.2. These are recorded versions, not a promise that every operating system exposes identical kernels or wheels.

Download the encoder at the exact revision:

```python
from huggingface_hub import snapshot_download
snapshot_download(
    "sentence-transformers/all-MiniLM-L6-v2",
    revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    local_dir="local_data/minilm",
    allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                    "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"],
)
```

Then:

```bash
python src/analysis/minilm_followup.py --parent local_data/transfer_analysis_inputs.zip --continuation local_data/continuation_analysis_inputs.zip --model-dir local_data/minilm --out reproduced/minilm
```

The required `src/analysis/ANALYSIS_PLAN.md` companion file is included. The output-folder identity includes the derived archive and actual local model-file hashes. Never overwrite caches from another identity. The published model file includes a position-index buffer omitted from the earlier locally re-saved file; tensor equality, not just filename equality, was checked in the recorded follow-up.

No raw embedding cache is required for Level 1. Omitting that large cache keeps the repository easy to publish. Level 3 records its own cache for reuse.

## Level 4: inspect or rerun GPU training

Read [the notebook guide](NOTEBOOKS.md) first. Lab 07 is the recorded full experiment. Lab 08 is an **exact continuation of the original trusted parent lineage**, not a generic warm-start trainer. It checks all frozen parent hashes, including optimizer state, and requires the recorded environment fingerprint. A newly rerun Lab 07 archive will not automatically pass that old manifest.

Original adapters, base weights and optimizer checkpoints are excluded. You cannot reproduce the original continuation from this repository alone. Use your own trusted original archives or design a new named lineage; do not bypass the frozen checks. Training notebooks may mount Google Drive when you choose to execute them.

The environment fix uses `venv --without-pip --system-site-packages` and kernel pip to handle Colab's missing `ensurepip`, while keeping its CUDA PyTorch build. Do not mix earlier notebook package installations into the recorded experiment. Historical package drift is a documented limitation.

The source files in `src/training/` retain the recorded runner bytes and fingerprints. `lab07_parent.py` is deliberately duplicated because the continuation imports and hashes it. Refactoring it would require a new experiment identity, not a cosmetic rename.

## Generated artifacts and editing

`release_manifest.json` describes this delivered snapshot. After intentional edits, review the diff, run tests and regenerate the manifest with `python scripts/verify_release.py --write-manifest`. Do not regenerate it merely to hide an unexpected mismatch. No prior Git history is manufactured by this package.
