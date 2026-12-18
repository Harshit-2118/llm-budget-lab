import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_cpu as b


class TestProtocol(unittest.TestCase):
    def test_clock(self):
        clock = iter([0, 1000000, 2000000, 5000000])
        samples = [b.timed(lambda: None, lambda: next(clock))[1] for _ in range(2)]
        median, p95 = b.stats(samples)
        self.assertEqual(median, 2)
        self.assertAlmostEqual(p95, 2.9)

    def test_identity(self):
        for bad in [["b", "a"], ["a"], ["a", "a"]]:
            with self.assertRaises(ValueError):
                b.validate(bad, ["a", "b"])

    def test_tail_and_repeat(self):
        class Echo:
            def predict(self, texts):
                return texts

        rows = [dict(text=str(i)) for i in range(17)]
        pairs, sizes, _ = b.batches(Echo(), rows, 16)
        self.assertEqual(sizes, [16, 1])
        self.assertEqual(pairs, b.batches(Echo(), rows, 1)[0])
        self.assertEqual([p for _, p in pairs], [str(i) for i in range(17)])

    def test_split(self):
        d = b.read_json(b.ROOT / "evidence/splits.json")
        self.assertTrue(
            {x["row_id"] for x in b.training_rows(d)}.isdisjoint(
                x["row_id"] for x in d["probe"]
            )
        )


class OfflineTest(unittest.TestCase):
    def test_missing_model(self):
        b.platform.platform()
        b.platform.processor()
        import tempfile
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with patch.object(b, "ROOT", root), patch.object(
                b, "LOCAL", root
            ), patch.object(sys, "argv", ["bench"]), patch.object(
                b.subprocess, "check_output", return_value=b'{"prediction_sha":"same"}'
            ) as run:
                b.main()
                report = b.read_json(root / "reproduced/benchmark.json")
                self.assertEqual(run.call_count, 3)
                self.assertEqual(list(report["runs"]), ["tfidf"])
                self.assertIn("TF-IDF only", report["scope"])


class PublishedResults(unittest.TestCase):
    def test_runs(self):
        data = b.read_json(b.ROOT / "results/benchmark.json")
        for name in ["tfidf", "minilm_prototype"]:
            runs = data["runs"][name]
            self.assertEqual(len(runs), 3)
            self.assertEqual(len({r["prediction_sha"] for r in runs}), 1)
            for r in runs:
                self.assertEqual(r["mismatches"], 0)
                self.assertEqual(r["batch_sizes"], [16] * 140 + [6])

    def test_abstention(self):
        data = b.read_json(b.ROOT / "results/abstention.json")
        cases = b.read_json(b.ROOT / "configs/abstention_v1.json")

        def families(split):
            return {k for g in cases[split].values() for k in g}

        self.assertTrue(families("development").isdisjoint(families("evaluation")))
        self.assertEqual(len(data["examples"]), 24)
        for row in data["examples"]:
            self.assertEqual(row["accepted"], row["margin"] >= data["threshold"])
        self.assertEqual(
            sum(r["accepted"] for r in data["examples"] if r["kind"] == "unrelated"), 5
        )
