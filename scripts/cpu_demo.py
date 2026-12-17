"""Run the Lab 07 block-one lexical TF-IDF baseline on CPU."""

import argparse
import json
import urllib.request
from pathlib import Path

from evidence_io import read_json
from restore_public_text import ROOT, URL, restore

SUBSET = "b1_lexical"


def training_rows(data):
    plans = read_json(ROOT / "evidence/manifests.json")
    plan = next(p for p in plans if p["id"] == SUBSET)
    return [data["reference"][i] for i in plan["indices"]]


def fit(rows):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.svm import LinearSVC

    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
                ),
            ),
        ]
    )
    classifier = LinearSVC(C=1.0, random_state=42, dual="auto", max_iter=10000)
    model = Pipeline([("features", features), ("classifier", classifier)])
    return model.fit([r["text"] for r in rows], [r["category"] for r in rows])


def check_predictions(predictions):
    records = read_json(ROOT / "evidence/cpu_predictions.json")
    expected = next(
        r["predictions"]
        for r in records
        if r["subset"] == SUBSET and r["consumer"] == "tfidf"
    )
    if predictions != expected:
        raise ValueError(
            "CPU labels differ from the archive. Check package versions and data order."
        )
    return len(expected)


def rank(labels, scores):
    ordered = sorted(zip(labels, scores, strict=True), key=lambda pair: -pair[1])
    return [
        {"intent": str(label), "score": round(float(score), 4)}
        for label, score in ordered[:3]
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--fetch",
        action="store_true",
        help="Download the public BANKING77 training CSV",
    )
    source.add_argument(
        "--csv", type=Path, help="Use a local copy of the original training CSV"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare every evaluation label with the archive",
    )
    parser.add_argument("queries", nargs="*", help="One quoted string per query")
    args = parser.parse_args()
    if not args.verify and not args.queries:
        parser.error("Supply a quoted query or --verify.")
    if any(not q.strip() for q in args.queries):
        parser.error("Queries must contain text.")
    try:
        if args.fetch:
            with urllib.request.urlopen(URL, timeout=30) as response:
                raw = response.read()
        else:
            raw = args.csv.read_bytes()
        data = restore(raw)
        model = fit(training_rows(data))
        result = {"subset": SUBSET}
        if args.verify:
            evaluation = data["development"] + data["probe"]
            predictions = model.predict([r["text"] for r in evaluation]).tolist()
            result["matched_archived_labels"] = check_predictions(predictions)
        if args.queries:
            result["top_three_per_query"] = [
                rank(model.classes_, scores)
                for scores in model.decision_function(args.queries)
            ]
        print(json.dumps(result, indent=2))
    except ImportError:
        parser.error(
            "Install dependencies with python -m pip install -r configs/requirements-analysis.txt"
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
