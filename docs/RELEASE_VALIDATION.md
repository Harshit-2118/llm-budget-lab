# Release validation

Validated locally on 11 December 2026 using Python 3.12.16.

- Dependency-free replay passed for 18 Lab 07 runs, 18 Lab 08 development endpoints, six new epoch-4 probe endpoints and 108 archived routing policies.
- Nine portfolio tests passed, including changed-prediction and reordered-query rejection, macro averaging, subset identity/class balance, source syntax, notebook cleanliness, local Markdown links and snapshot hashes.
- The public training CSV was downloaded and matched the recorded SHA-256. Split text was restored through the indexed evidence helper. No official test download occurred.
- All four advanced CPU diagnostic commands completed from derived analysis inputs. Their results remain retrospective and share the same historical query panel.
- Notebook code was preserved while outputs, execution counts and cloud metadata were stripped. Eight notebooks are included; Lab 06 remains explicitly unexecuted at pretrained-model scale.
- A publication scan found no private workspace/Library identifiers or literal credential patterns among the included text files. No weights, optimizer binaries, caches, private screenshots or account receipts are packaged.
- The plot was rebuilt from recorded CSVs. Its labels, endpoint scope and fourfold-exposure note were visually inspected.

The final ZIP is checked for CRC integrity and its extracted copy must pass manifest verification, result replay and the nine tests again. GitHub Actions is prepared for Python 3.12/3.13, but remote CI and publication have not occurred in this workspace. No GPU training was rerun during packaging.

## GitHub publication verification — 11 December 2026

Before publication, the ZIP passed CRC validation and all 184 original manifest entries matched their SHA-256 hashes using normalized POSIX paths. The original verifier used platform-dependent path strings, which failed on Windows despite matching file bytes. The verifier now uses `Path.as_posix()` for portable manifest keys; the manifest was explicitly regenerated after this reviewed code and documentation change. Prediction evidence and recorded metrics were not edited.

Local publication checks use Windows with Python 3.11.9 and `PYTHONUTF8=1` because this host does not have the documented Python 3.12/3.13 runtimes. Remote GitHub Actions results must be checked separately; the packaging validation above records earlier checks rather than a remote CI outcome.
