# Problems encountered and improvements made

## Colab environment creation failed

The initial `python -m venv --system-site-packages` failed when the runtime lacked working `ensurepip`. The corrected Lab 07/08 setup creates the environment with `--without-pip`, then uses the kernel's pip to install into that interpreter. It also repairs a partial environment rather than assuming that an existing directory is valid. The CUDA PyTorch build is preserved and constrained.

The fix is in the archived notebook setup cells. It addresses that observed environment failure; future Colab images may have different constraints. Do not copy unrelated installation cells from other labs into the experiment.

## Pip reported conflicts with unrelated notebook packages

Earlier globally installed versions conflicted with preinstalled Gradio/Diffusers dependencies. The project moved toward isolated experiment dependencies and explicit imported-version checks. A successful pip command is not proof that a running notebook imported the intended versions; notebook state and restart requirements matter.

This is why the decoding diagnostic's version drift is retained as a limitation rather than hidden by rewriting its environment metadata.

## Tokenization returned an object instead of a list

A preprocessing cell attempted to concatenate `BatchEncoding` with a Python list. The encoding path was corrected to extract `input_ids` consistently. Sequence lengths, assistant masks and concatenation boundaries must be checked before training. Silent truncation or incorrectly masking answer tokens can invalidate apparent learning.

Cell numbers are not stable after edits. Use the full named notebook stage or versioned runner rather than replacing an unidentified cell that happens to start with `import json`.

## Generated JSON was valid but the label was wrong

JSON parsing, schema/allowed-label validity and exact semantic correctness were tracked separately. A plausible alias still failed the declared canonical task. The trie decoder enforces the format and allowed strings; it cannot fix an incorrect intent choice automatically.

## Longer training looked much better

The one-pass endpoint did not characterize the longer recipe. Lab 08 resumes state rather than starting a fresh optimizer and calling it continuation. Its improvement is reported with the increased exposure, training time and scope. It does not establish that every weak LLM baseline only needs more epochs.

## A local model hash differed from the publisher file

The local MiniLM artifact was a re-saved representation. Comparison against the pinned publisher artifact found 103 identical shared tensors; the publisher also stored a standard position-index buffer. The recovery then reproduced all 23,679 saved predictions. File hashes and tensor values answer different provenance questions; neither discrepancy was silently ignored.

## Saving the notebook and GPU allowance were separate issues

An observed notebook save conflict was treated separately from exhausted free compute. Result ZIPs and notebook copies were preserved. The project did not assume a guaranteed midnight reset or paid-plan access. The final CPU reviews did not require another Colab GPU session.

## Why not keep tuning the gate?

The historical probe had already informed many choices. Another threshold/feature sweep could overfit that panel without demonstrating a distinct method. The project instead completed the missing MiniLM-score baseline, reported the small result, and closed the current research branch.
