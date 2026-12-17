"""Offline checks for the demo and the README comparison."""

import statistics
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cpu_demo
import reproduce_results as replay


class DemoTests(unittest.TestCase):
    def test_fit_rows_only_come_from_lexical_reference(self):
        data = replay.load(ROOT / "evidence/splits.json")
        rows = cpu_demo.training_rows({"reference": data["reference"]})
        plan = replay.load(ROOT / "evidence/manifests/b1_lexical.json")[0]
        self.assertEqual(len(rows), 1232)
        self.assertEqual([row["row_id"] for row in rows], plan["row_ids"])

    def test_rank_preserves_negative_scores(self):
        result = cpu_demo.rank(["a", "b", "c", "d"], [-1, -0.1, -3, -0.5])
        self.assertEqual([r["intent"] for r in result], ["b", "d", "a"])
        self.assertEqual(result[0]["score"], -0.1)

    def test_archive_comparison_detects_changed_label(self):
        records = replay.load(ROOT / "evidence/cpu_predictions/b1_lexical.json")
        labels = next(r["predictions"] for r in records if r["consumer"] == "tfidf")
        self.assertEqual(cpu_demo.check_predictions(labels), 2631)
        with self.assertRaises(ValueError):
            cpu_demo.check_predictions(["wrong"] + labels[1:])

    def test_reject_changed_csv(self):
        with self.assertRaisesRegex(ValueError, "CSV hash"):
            cpu_demo.restore(b"wrong data")

    def test_readme_matches_replayed_block_one_results(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        runs = replay.compute(ROOT)["lab08"]
        routes = replay.lines(ROOT / "evidence/routing_decisions.jsonl")
        for method, name in [
            ("random", "Random"),
            ("lexical", "Lexical coverage"),
            ("semantic", "Semantic coverage"),
        ]:
            selected = [
                r
                for r in routes
                if r["method"] == method
                and r["features"] == "plus_minilm"
                and r["family"] == "error_logistic"
                and r["policy"] == "dev_top_10pct"
            ]
            self.assertEqual(len(selected), 2)
            self.assertEqual(len({r["seed"] for r in selected}), 2)
            base, routed, calls = [
                statistics.mean(float(r[key]) for r in selected)
                for key in ("baseline_macro", "macro_accuracy", "route_fraction")
            ]
            lora = next(
                r["probe"] for r in runs if r["epoch"] == 4 and r["method"] == method
            )
            self.assertIn(
                f"| {name} | {base:.2%} | {lora:.2%} | {routed:.2%} | {calls:.2%} |",
                readme,
            )
