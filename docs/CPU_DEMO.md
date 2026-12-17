# Run a BANKING77 classifier on your laptop

The demo fits the Lab 07 word and character TF-IDF baseline on CPU. It uses the 1,232 examples in the block 1 lexical subset, 16 per intent. Each invocation fits once and handles all quoted queries in order. It needs no GPU, API key, checkpoint or model download.

## Quick start

From the repository root, use Python 3.12 or 3.13 in a virtual environment. On Windows PowerShell you can run these commands without activating the environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r configs/requirements-analysis.txt
.\.venv\Scripts\python.exe scripts/cpu_demo.py --fetch --verify "How do I activate my card?"
```

On Linux or macOS, use the following commands.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r configs/requirements-analysis.txt
.venv/bin/python scripts/cpu_demo.py --fetch --verify "How do I activate my card?"
```

The fetch option downloads the [public training CSV](https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv) on each invocation. It checks the recorded SHA-256 before use. Query text stays local. Use fictional examples because terminal history may retain your input.

For offline use after installing dependencies, save the original CSV without editing it. With the environment active, run

```bash
python scripts/cpu_demo.py --csv train.csv "My card still has not arrived" "What is the weather today?"
```

## Read the output

Each query produces three ranked intent names and raw linear SVM scores. A higher score ranks earlier. Scores can be negative and have no probability interpretation.

| Example | Highest-ranked intent | What to notice |
|---|---|---|
| How do I activate my card? | `activate_my_card` | A clear request gets the expected label. |
| My card still has not arrived | `transfer_not_received_by_recipient` | The classifier confuses a missing card with a missing transfer. The correct intent, `card_arrival`, ranks second. |
| What is the weather today? | `top_up_limits` | The classifier must choose from 77 labels even for unrelated text. |

The optional `--verify` flag compares the fitted classifier's predictions in order with the archive. Expect `"matched_archived_labels": 2631` for 385 development and 2,246 probe queries. This counts agreement with saved predictions, including wrong predictions. It does not measure accuracy. No evaluation text enters the TF-IDF vocabulary or classifier fit.

The feature union combines word unigrams and bigrams with character sequences of length 3–5 inside word boundaries. Both use sublinear term frequency. A linear SVM scores the intents. This demo runs only that baseline. The [architecture](ARCHITECTURE.md) explains how MiniLM and LoRA fit into the larger experiment.

If verification fails, check the original CSV bytes, dependency pins and [snapshot hashes](REPRODUCTION.md). Never replace archived predictions to make a check pass.
