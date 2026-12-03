"""Small controlled checks for CUDA OOM recovery, resumability, and holdout invariance."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import extract_text_features_5090 as extractor
import evaluate_text_ablation_5090 as evaluator
from prepare_text_ablation_5090 import sha256


class FakeOOM(Exception):
    pass


class FakeCUDA:
    OutOfMemoryError = FakeOOM

    def __init__(self):
        self.cache_releases = 0

    def empty_cache(self):
        self.cache_releases += 1

    def reset_peak_memory_stats(self):
        pass

    def synchronize(self):
        pass

    def max_memory_allocated(self):
        return 512

    def max_memory_reserved(self):
        return 640


class FakeEncoding:
    def __init__(self, words):
        self.input_ids = [int(word) for word in words]

    def word_ids(self):
        return list(range(len(self.input_ids)))


class FakeTokenizer:
    bos_token_id = 99

    def __call__(self, words, **kwargs):
        return FakeEncoding(words)


class AblationRecoveryTests(unittest.TestCase):
    def test_ridge_checkpoint_rejects_a_changed_identity_or_parameter(self):
        models = [evaluator.StandardizedRidge(np.zeros(size), np.ones(size), np.arange(size + 1.0), evaluator.ALPHA)
                  for size in range(1, 5)]
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "reader-0-text-0.npz"
            evaluator.save_fold_checkpoint(path, "valid", models)
            restored = evaluator.load_fold_checkpoint(path, "valid")
            for saved, loaded in zip(models, restored, strict=True):
                np.testing.assert_array_equal(saved.coefficients, loaded.coefficients)
            with self.assertRaisesRegex(ValueError, "changed train/test masks"):
                evaluator.load_fold_checkpoint(path, "another-cell")
            with np.load(path, allow_pickle=False) as checkpoint:
                arrays = {name: checkpoint[name] for name in checkpoint.files}
            arrays["D_coefficients"][0] += 1
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, "checkpoint integrity"):
                evaluator.load_fold_checkpoint(path, "valid")

    def test_injected_oom_splits_windows_then_logits_and_preserves_order(self):
        windows = extractor.split_windows(list(range(25)), 99, 9, 3, 0, 0)
        cuda = FakeCUDA()
        retries = []
        successful_tokens = []

        def injected_score(_model, batch, _pad, _torch, logits_chunk, _amp):
            if len(batch) > 1 or logits_chunk > 1:
                raise FakeOOM("injected, no CUDA allocation")
            successful_tokens.extend(batch[0].targets)
            return np.column_stack([batch[0].targets, batch[0].targets])

        with patch.object(extractor, "score_batch", side_effect=injected_score):
            result = extractor.adaptive_score(None, windows, 99, SimpleNamespace(cuda=cuda), 4, True, retries)
        self.assertTrue(any(event["batch_size"] > 1 for event in retries))
        self.assertTrue(any(event["batch_size"] == 1 and event["vocab_logits_chunk"] == 2 for event in retries))
        self.assertEqual(cuda.cache_releases, len(retries))
        self.assertEqual(successful_tokens, list(range(25)))
        np.testing.assert_array_equal(result[:, 0], np.arange(25))

    def test_checkpoint_restarts_after_partial_failure_then_reuses_all_blocks(self):
        fake_torch = SimpleNamespace(cuda=FakeCUDA(), are_deterministic_algorithms_enabled=lambda: True)
        model = SimpleNamespace(config=SimpleNamespace(n_positions=4))
        args = SimpleNamespace(overlap=2, batch_size=1, logits_chunk=4, precision="bfloat16", seed=20261203)
        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            items_file = work / "items.csv"
            pd.DataFrame({"document": ["a"] * 6 + ["b"] * 3, "text": ["a"] * 6 + ["b"] * 3,
                          "item": [0, 1, 2, 3, 4, 5, 0, 1, 2], "word": list(range(1, 10))}).to_csv(items_file, index=False)
            prepared = {"corpora": {"fixture": {"items_file": items_file.name, "items_sha256": sha256(items_file)}}}
            first_attempt = []
            resumed = []

            def scores(window):
                targets = np.array(window.targets, dtype=np.float32)
                return np.column_stack([targets, targets / 10])

            def interrupt(_model, batch, *_):
                if first_attempt:
                    raise InterruptedError("injected interruption after one atomic checkpoint")
                first_attempt.append(batch[0].ordinal)
                return scores(batch[0])

            def resume(_model, batch, *_):
                resumed.append(batch[0].ordinal)
                return scores(batch[0])

            run_args = (work, work, "fixture", prepared, model, FakeTokenizer(), fake_torch, args, {"revision": "fixture"})
            with patch.object(extractor, "adaptive_score", side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    extractor.extract_corpus(*run_args)
            self.assertEqual(len(list(work.glob("checkpoints/fixture/block-*.npz"))), 1)
            with patch.object(extractor, "adaptive_score", side_effect=resume):
                record = extractor.extract_corpus(*run_args)
            self.assertEqual(record["blocks_reused_this_invocation"], 1)
            self.assertTrue(set(first_attempt).isdisjoint(resumed))
            features = pd.read_csv(work / record["feature_file"])
            np.testing.assert_array_equal(features["surprisal_nats"], np.arange(1, 10))
            np.testing.assert_allclose(features["entropy_nats"], np.arange(1, 10) / 10, atol=1e-7)
            with patch.object(extractor, "adaptive_score", side_effect=AssertionError("recomputed cached block")):
                reused = extractor.extract_corpus(*run_args)
            self.assertEqual(reused["blocks_reused_this_invocation"], record["blocks_total"])
            self.assertEqual(reused["feature_sha256"], record["feature_sha256"])

    def test_held_reader_or_text_targets_cannot_change_intersection_predictions(self):
        rows = [(i, j, item) for i in range(5) for j in range(5) for item in range(1, 6)]
        frame = pd.DataFrame(rows, columns=["reader_fold", "text_fold", "item"])
        frame["reader"] = frame["reader_fold"].astype(str)
        frame["text"] = frame["text_fold"].astype(str)
        frame["document"] = frame["text"]
        frame["log_trt"] = frame["item"] * 0.5 + frame["reader_fold"] * 0.7 + frame["text_fold"] / 3
        for index, column in enumerate(evaluator.FEATURES, start=1):
            frame[column] = frame["item"] ** index
        original, folds, _ = evaluator.cross_fit(frame, "fixture")
        self.assertEqual(len(folds), 25)
        self.assertEqual(folds["test_rows"].sum(), len(frame))
        altered = frame.copy()
        exposed_to_holdout = frame["reader_fold"].eq(1) | frame["text_fold"].eq(2)
        altered.loc[exposed_to_holdout, "log_trt"] += altered.loc[exposed_to_holdout, "item"] * 11
        counterfactual, _, _ = evaluator.cross_fit(altered, "fixture")
        intersection = frame["reader_fold"].eq(1) & frame["text_fold"].eq(2)
        np.testing.assert_array_equal(original.loc[intersection, evaluator.PREDICTIONS],
                                      counterfactual.loc[intersection, evaluator.PREDICTIONS])


if __name__ == "__main__":
    unittest.main()
