import ast, json, re, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import reproduce_results as replay
import verify_release


class PortfolioTests(unittest.TestCase):
    def test_all_archived_headlines_and_routes(self):
        r = replay.compute(ROOT)
        self.assertEqual(r["lab07_probe_predictions"], 40428)
        self.assertEqual(r["lab08_development_predictions"], 6930)
        self.assertEqual(r["lab08_new_probe_predictions"], 13476)
        self.assertEqual(r["routing_policies_replayed"], 108)
        self.assertAlmostEqual(
            r["lab07"]["lora"]["lexical"], 0.5279367249292062, places=12
        )
        self.assertAlmostEqual(
            r["minilm_followup"]["mean_gain_pp"], 0.17316017316017138, places=10
        )

    def test_macro_weights_classes_equally(self):
        self.assertEqual(replay.macro([True, True, False], ["a", "a", "b"]), 0.5)
        with self.assertRaises(ValueError):
            replay.macro([True], ["a", "b"])

    def test_changed_prediction_is_rejected(self):
        p = next((ROOT / "evidence/lab07/predictions").glob("*.jsonl"))
        rows = replay.lines(p)
        gold = replay.load(ROOT / "evidence/splits.json")["probe"]
        labels = replay.load(ROOT / "evidence/splits.json")["labels"]
        rows[0]["prediction"] = next(x for x in labels if x != rows[0]["prediction"])
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "changed.jsonl"
            f.write_text("\n".join(json.dumps(x) for x in rows))
            with self.assertRaises(ValueError):
                replay.verify_predictions(f, gold, labels)

    def test_wrong_row_order_is_rejected(self):
        p = next((ROOT / "evidence/lab07/predictions").glob("*.jsonl"))
        rows = replay.lines(p)
        rows[0], rows[1] = rows[1], rows[0]
        splits = replay.load(ROOT / "evidence/splits.json")
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "reordered.jsonl"
            f.write_text("\n".join(json.dumps(x) for x in rows))
            with self.assertRaises(ValueError):
                replay.verify_predictions(f, splits["probe"], splits["labels"])

    def test_subsets_preserve_class_balance_and_identity(self):
        splits = replay.load(ROOT / "evidence/splits.json")
        plans = replay.load(ROOT / "evidence/manifests.json")
        self.assertEqual(len(plans), 9)
        from collections import Counter

        for p in plans:
            self.assertEqual(len(set(p["indices"])), 1232)
            rows = [splits["reference"][i] for i in p["indices"]]
            self.assertEqual(set(Counter(r["category"] for r in rows).values()), {16})
            self.assertEqual(p["row_ids"], [r["row_id"] for r in rows])

    def test_python_sources_parse(self):
        for p in (
            list((ROOT / "scripts").glob("*.py"))
            + list((ROOT / "src").rglob("*.py"))
            + list((ROOT / "examples").glob("*.py"))
        ):
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    def test_markdown_local_links_exist(self):
        for p in ROOT.rglob("*.md"):
            if any(x in p.parts for x in ["local_data", "reproduced", ".venv", ".git"]):
                continue
            text = p.read_text(encoding="utf-8")
            for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text):
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                dest = target.split("#")[0]
                if dest:
                    self.assertTrue(
                        (p.parent / dest).exists(), f"{p.relative_to(ROOT)} -> {target}"
                    )

    def test_snapshot_manifest(self):
        self.assertGreater(verify_release.verify(ROOT), 100)

    def test_notebooks_clean_and_complete(self):
        paths = list((ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(paths), 8)
        for p in paths:
            nb = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            for c in nb["cells"]:
                if c["cell_type"] == "code":
                    self.assertEqual(c["outputs"], [])
                    self.assertIsNone(c["execution_count"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
