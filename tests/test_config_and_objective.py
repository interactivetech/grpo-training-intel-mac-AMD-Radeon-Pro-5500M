import unittest
from pathlib import Path
from grpo_qwen3.config import GRPOConfig, validate_config, load_config
from grpo_qwen3.data_split import validation_indices, training_indices
from grpo_qwen3.objective import gradient_multiplier, sequence_denominator


class ConfigTests(unittest.TestCase):
    def test_all_configs_load(self):
        for path in Path("configs").glob("*.json"):
            with self.subTest(path=path):
                load_config(path)

    def test_matched_distribution(self):
        for overrides in ({"train_top_p": 0.8}, {"train_top_k": 20},
                          {"train_min_p": 0.1}, {"train_repetition_penalty": 1.1},
                          {"group_size": 1}, {"train_do_sample": False},
                          {"policy_iterations": 2, "train_sampling_policy": "legacy"}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                validate_config(GRPOConfig(**overrides))
        validate_config(GRPOConfig(train_sampling_policy="legacy", train_top_k=20))

    def test_validation_disjoint(self):
        heldout = validation_indices(100, 20, 2026)
        train = training_indices(100, 20, 2026, 42, max_examples=30)
        self.assertFalse(set(heldout) & set(train))
        self.assertEqual(train, training_indices(100, 20, 2026, 42, max_examples=30))
        with self.assertRaises(ValueError):
            training_indices(100, 20, 2026, 42, explicit=[heldout[0]])

    def test_partial_and_masked_windows(self):
        self.assertEqual(gradient_multiplier("grpo", 32, 4, 100), 8)
        self.assertEqual(gradient_multiplier("dr_grpo", 32, 16, 1000, 128), 1/64)
        self.assertEqual(gradient_multiplier("dapo", 32, 16, 128), 0.25)
        self.assertIsNone(gradient_multiplier("grpo", 32, 0, 0))
        self.assertEqual(sequence_denominator("grpo", 50, 128), 50)
        self.assertEqual(sequence_denominator("dr_grpo", 50, 128), 128)
        self.assertEqual(sequence_denominator("dapo", 50, 128), 1)
