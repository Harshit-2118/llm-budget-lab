# Architecture and artifact flow

## How the comparison works

```mermaid
flowchart TD
    A["BANKING77 training CSV · 9,999 unique texts"] --> B["Reference pool · 7,368"]
    A --> C["Development · 385 and exploratory probe · 2,246"]
    B --> D["Random, lexical or semantic selection · 1,232 rows"]
    D --> E["TF-IDF + linear SVM"]
    D --> F["Frozen MiniLM prototypes"]
    D --> G["Qwen + LoRA · one pass"]
    G --> H["Block 1 only · resume through pass four"]
    E --> I["Aligned predictions by query ID"]
    F --> I
    G --> I
    H --> I
    C --> I
    I --> J["Fit routing rules on development predictions"]
    J --> K["Replay decisions on the exploratory probe"]
    I --> K
```

The [CPU demo](CPU_DEMO.md) follows only the lexical selection and TF-IDF branch for block 1. The router comparison uses saved outputs. Call fractions describe simulated routing.

## Training path

The experiment creates training-only candidate representations, subset manifests, tokenized examples and immutable study metadata. A selected subset feeds a pretrained causal LM with LoRA modules. The prompt supplies the label contract; loss is masked to the assistant answer. Microbatches accumulate gradients before AdamW updates. Checkpoints retain adapter, optimizer, scaler and random state.

Evaluation records the raw response, parsed prediction, target, row hash and metric flags. The canonical decoder restricts valid token paths. Original runners fingerprint inputs and code so a resumed experiment cannot silently inherit a different subset or software stack.

## CPU path

The same selected examples feed TF-IDF/SVM and frozen embedding prototypes. Their predictions establish cheap controls. Offline analyses join predictions on stable row hashes and measure selector utility, paired errors, oracle complementary value and learned routing policies.

The final follow-up reconstructs MiniLM scores and insists on reproducing all saved labels before testing score-derived features. A separate check compares the locally re-saved model's tensor values to its pinned publisher artifact.

## Publication snapshot

This repository contains **normalized exported evidence**. Redundant per-row environment identity fields were removed, while targets, outputs and correctness fields were retained. Original archive hashes and run metadata remain separate. Large split/subset/CPU JSON collections are represented by small index files and per-part JSON to simplify publishing; `scripts/evidence_io.py` restores the logical collections. This reduces size without pretending that the normalized files are the original checkpoint archives.

The dependency-free replay verifies individual outputs and routing masks. Advanced CPU scripts can reconstruct text from the public training CSV and run from explicitly derived analysis inputs. Exact GPU continuation remains dependent on original trusted states, excluded from Git.

## Important boundaries

- `evidence/` is the immutable v1 snapshot; tests verify its claims.
- `results/` contains derived tables, not an unseen test leaderboard.
- `reproduced/` and `local_data/` are ignored work products.
- `src/training/` preserves original runner bytes; changes require a new experiment lineage.
- The CI workflow runs only CPU evidence checks. It neither mounts Drive nor downloads models or training data.

Full recorded model/environment parameters are in `configs/`. They are evidence of the original execution, not universal hardware-independent requirements.
