"""Exercise the real CPU pipeline without downloading banking data."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cpu_demo


class InferenceSmokeTest(unittest.TestCase):
    def test_batch_predictions_and_rankings(self):
        examples = {
            "activate": ["activate card", "activate a new card"],
            "transfer": ["send money", "send money by transfer"],
            "cash": ["withdraw cash", "withdraw cash at ATM"],
        }
        model = cpu_demo.fit(
            [
                {"text": text, "category": label}
                for label, texts in examples.items()
                for text in texts
            ]
        )
        queries = ["withdraw some cash", "activate my card", "send money now"]
        expected = ["cash", "activate", "transfer"]
        self.assertEqual(model.predict(queries).tolist(), expected)
        scores = model.decision_function(queries)
        for row, label in zip(scores, expected, strict=True):
            ranked = cpu_demo.rank(model.classes_, row)
            self.assertEqual(ranked[0]["intent"], label)
            self.assertEqual({r["intent"] for r in ranked}, set(examples))


if __name__ == "__main__":
    unittest.main()
