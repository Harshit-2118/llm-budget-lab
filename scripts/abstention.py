"""Development-only threshold selection and family-held-out stress test."""

from benchmark_cpu import ROOT, LOCAL, restore, training_rows, fit, read_json, json


def main():
    data = restore((LOCAL / "train.csv").read_bytes())
    model = fit(training_rows(data))
    families = read_json(ROOT / "configs/abstention_v1.json")

    def panel(split):
        return [
            (kind, family, text)
            for kind, groups in families[split].items()
            for family, examples in groups.items()
            for text in examples
        ]

    dev = panel("development")
    test = panel("evaluation")
    if {f for _, f, _ in dev} & {f for _, f, _ in test}:
        raise ValueError("Family leakage")

    def score(texts):
        for row in model.decision_function(texts):
            a, b = row.argsort()[-2:]
            yield float(row[b] - row[a]), str(model.classes_[b])

    def banking(split):
        rows = data[split]
        return [
            (margin, pred == r["category"])
            for (margin, pred), r in zip(
                score([r["text"] for r in rows]), rows, strict=True
            )
        ]

    bank = banking("development")
    reject = list(score([t for _, _, t in dev]))

    def utility(t):
        return sum(m >= t and ok for m, ok in bank) / len(bank) + sum(
            m < t for m, _ in reject
        ) / len(reject)

    threshold = max(sorted({0.0, *[m for m, _ in bank]}), key=utility)
    probe = banking("probe")
    keep = [ok for m, ok in probe if m >= threshold]
    examples = [
        dict(kind=k, family=f, text=t, prediction=p, margin=m, accepted=m >= threshold)
        for (k, f, t), (m, p) in zip(test, score([t for _, _, t in test]), strict=True)
    ]
    result = dict(
        threshold=threshold,
        probe_size=len(probe),
        accepted=len(keep),
        correct=sum(keep),
        original_correct=sum(ok for _, ok in probe),
        examples=examples,
    )
    out = ROOT / "reproduced/abstention.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
