import json
import tempfile
import unittest
from pathlib import Path
from decimal import Decimal
from grpo_qwen3.reward import (extract_final_answer, reward_score, score_completion,
                              canonical_format, compute_group_advantages)
from grpo_qwen3.regrade import regrade


class RewardTests(unittest.TestCase):
    def test_real_regressions(self):
        cases = [
            ("#### Cynthia will spend $16.00 on ice cream after 60 days.", "16"),
            ("#### Rosie can run 50 miles in 7 hours.", "50"),
            ("#### $\\boxed{160}$ red roses must be delivered by 5 pm.", "160"),
            ("#### Ella would earn $132 after 12 hours of dog walking.", "132"),
            ("#### Terry spends $75.00 on yogurt over 30 days.", "75"),
            ("#### Final Answer: Vincent saves $6.00 by buying 18 flowers at the better price.", "6"),
            ("#### After 5 days, Bobby's lunches and breaks add up to $12.5$ hours.", "12.5"),
            ("#### 18", "18"),
            ("#### $70,000", "70000"),
            ("3####", "3"),
            ("### Final Answer:\n$$\n\\boxed{18}\n$$", "18"),
            ("#### Final Answer: 180 meters", "180"),
            ("#### Final Answer: **20%**.", "20"),
            ("#### 16 + 10 = 26 gifts", "26"),
            ("#### Step 1: 2 + 2 = 4\n#### Final Answer: 7", "7"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(extract_final_answer(text), Decimal(expected))

    def test_ambiguity(self):
        for text in ("#### 4 or 7", "#### 4\n#### 7", "#### 1/2",
                     "#### \\boxed{4} or \\boxed{7}", "no answer"):
            self.assertIsNone(extract_final_answer(text), text)
        self.assertEqual(reward_score("#### 4 or 7", "7"), 0)

    def test_correctness_format_and_eos_separate(self):
        self.assertTrue(canonical_format("Reasoning\n#### -1,000.5"))
        self.assertFalse(canonical_format("#### 12\n#### 12"))
        self.assertFalse(canonical_format("#### 12 dogs"))
        self.assertFalse(canonical_format("#### $12"))
        p = score_completion("#### 12", "12", found_eos=True, format_bonus=0.1)
        self.assertTrue(p["correct"])
        self.assertAlmostEqual(p["reward"], 1.1)
        p = score_completion("#### 12", "12", truncated=True, found_eos=False,
                             require_eos=True)
        self.assertTrue(p["correct"])
        self.assertEqual(p["reward"], 0)

    def test_strict_anchor_legacy(self):
        text = "#### Rosie can run 50 miles in 7 hours."
        self.assertIsNone(extract_final_answer(text, "strict_after_hash"))
        self.assertEqual(extract_final_answer(text, "legacy_strict_after_hash"), Decimal(50))
        self.assertEqual(extract_final_answer(text, "legacy_final_numeric"), Decimal(7))
        self.assertEqual(extract_final_answer("#### 18.", "strict_after_hash"), Decimal(18))

    def test_advantages(self):
        self.assertEqual(compute_group_advantages([1,1,1,1]), [0]*4)
        self.assertEqual(compute_group_advantages([1,0], normalize=False), [0.5,-0.5])

    def test_offline_regrade_preserves_original(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "predictions.jsonl"
            source = json.dumps(dict(completion="#### Rosie ran 50 miles in 7 hours.",
                                     ground_truth="50", reward=0, extracted_answer="7")) + "\n"
            p.write_text(source)
            result = regrade(p, Path(d)/"new")
            self.assertEqual(result["correct"], 1)
            self.assertEqual(result["gained"], 1)
            self.assertEqual(p.read_text(), source)
            with self.assertRaises(ValueError):
                regrade(p, Path(d))
