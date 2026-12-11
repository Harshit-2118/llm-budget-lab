# GitHub publishing handoff

## Ready-to-paste instruction for the owner's connected ChatGPT account

> Publish the contents of the `llm-budget-lab` folder in this ZIP as a public repository named `llm-budget-lab` under my connected GitHub account. Read this handoff and README first. Put the folder's contents at the repository root, not inside another nested folder. Preserve the code, evidence, license, docs, PNG and `.github` files. Run the three verification commands if your environment supports execution. Do not rerun training, upload model weights, invent results, backdate commits or describe this as a published research paper. Use the repository description and topics below. If a repository with that name already exists, inspect it and use a new nonconflicting name instead of overwriting unrelated work. Report the actual URL and commit, and distinguish locally verified checks from GitHub Actions status. If the connector cannot create/upload files, say precisely what capability is missing and use an available Git/CLI route if authorized and supported. Do not claim publication until it succeeds.

## Repository metadata

- Suggested name: `llm-budget-lab`
- Description: `Reproducible T4 LoRA experiments with strong CPU baselines, constrained decoding, checkpoint continuation and auditable research decisions.`
- Topics: `llm`, `lora`, `peft`, `pytorch`, `banking77`, `reproducible-research`, `model-evaluation`, `machine-learning`
- Initial commit message: `Publish audited LLM Budget Lab portfolio snapshot`
- Optional release: tag `v1.0.0` only after the uploaded contents and checks are verified. Use CHANGELOG.md as the release summary.

## Upload procedure

1. Unzip and inspect the root. Do not merely upload the ZIP as the repository's only file.
2. Create the repository using the connected owner's account. This handoff contains no username, token, guessed identity or credentials.
3. Push all project files, including dot-directories. Use binary-preserving upload for the PNG. If a tool has per-call limits, upload in batches and keep the final manifest complete. Indexed evidence parts must all be included; the index is not a replacement for its part files. Create one initial commit when a Git-based route supports it; multiple honest upload commits are acceptable. Do not invent earlier history.
4. If execution is available, run `python scripts/verify_release.py`, `python scripts/reproduce_results.py` and `python -m unittest discover -s tests -v` before and after upload/checkout.
5. Verify README images and relative links. Do not add an owner-specific Colab badge until the actual repository URL is known. Keep the neutral citation author unless the owner supplies their preferred public name.
6. Report the URL, commit and actual check outcomes. A prepared CI workflow is not evidence of a successful remote CI run. Publishing connector capabilities vary; this ZIP cannot guarantee that any particular plugin has write access.

## Included versus excluded

Included: complete documentation, eight sanitized notebooks, original experiment runners, normalized prediction evidence, CSV/JSON results, routing decisions, tests and a static result figure.

Excluded: base weights, adapter/optimizer checkpoint binaries, raw embedding caches, private Drive material, Library receipts, personal screenshots, tokens and fabricated Git history. The public training text can be restored with a checksum-verified helper. Original checkpoint archives are required only for exact historical GPU continuation, not for the default evidence replay.

## Integrity contract

Preserve `release_manifest.json`. If an intentional edit is necessary, explain it, run checks and regenerate the manifest explicitly. Do not silently rewrite metrics, remove limitations, mark proposed v2 features as implemented, or replace exploratory evidence with official test claims.
