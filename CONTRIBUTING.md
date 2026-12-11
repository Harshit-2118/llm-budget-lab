# Contributing

Start by running the standard-library evidence replay and tests. Keep the archived v1 evidence intact; put new experiments in a separately named lineage and write their protocol before collecting outcomes. Record model/data revisions, selection and optimizer seeds, software versions, compute accounting and every evaluation query ID.

For a change, explain the observed problem, resulting behavior and validation. Report unfavorable runs and keep strong cheap-only controls. Do not turn a reused exploratory probe into a new final test, or claim a metric gain from a formatting change without checking what else changed.

After an intentional reviewed snapshot change, regenerate `release_manifest.json`. Never change hashes merely to suppress an unexplained verification failure. Do not commit weights, optimizer pickles, tokens, runtime caches or private data.
