import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from webeye_eval_20261203 import (
    Occurrences, duration_filter, duration_parameters, event_class, filter_step, hmm_and_spatial,
    relationship, winning_label,
)
from webeye_gpu_20261203 import Capture, CausalTransformer, Layout, make_batches, read


class DurationBoundaries(unittest.TestCase):
    def test_zipf_changes_only_source_durations_and_missing_has_shared_effect(self):
        common = {"mu": 5.0, "sigma": 0.8, "slope": 0.3, "zipf_center": 5.0}
        mu, scale = duration_parameters(np.array([3., np.nan, 7.]), common, (25, 1500))
        np.testing.assert_allclose(mu, [4.4, 5.0, 5.6])
        self.assertEqual(scale, 0.8)

    def test_duration_mass_moves_once_and_can_reach_any_other_occurrence(self):
        posterior = np.array([[0., .3, 0.], [0., .7, 0.]])
        hazard = np.full_like(posterior, .4)
        matrix = np.array([[0., 1.], [1., 0.]])
        result = filter_step(posterior, hazard, matrix, 1., np.ones(2))
        np.testing.assert_allclose(result, [[.28, 0., .18], [.12, 0., .42]])

    def test_strict_label_winner_uses_summed_alias_probability(self):
        score = np.array([.05, .26, .24, .45])
        label = winning_label(score, {None: [0], (2, "A"): [1, 2], (2, "B"): [3]})
        self.assertEqual(label, (2, "A"))

    def test_line_and_skip_confusion_are_distinct(self):
        left = (1, 0, 2)
        self.assertEqual(relationship(left, (3, 0, 4)), "same_line_forward_skip")
        self.assertEqual(relationship(left, (2, 1, 3)), "cross_line")
        self.assertEqual(event_class("same_line_backward_adjacent"), "same_line_adjacent")

    def test_sensor_vectors_and_predictions_ignore_all_validation_reference_labels(self):
        g = np.asarray([[0, 0, 0, 0, 0, 0], [.15, .15, .03, .2, .1, .2],
                        [.45, .15, .03, .2, .2, .2]], dtype=np.float32)
        labels = [None, (1, "one"), (2, "two")]
        states = {"x": Layout([None] * 3, g, labels, {label: [i] for i, label in enumerate(labels)})}
        occurrences = {"x": Occurrences(g[:, :2] * [1920, 1080], np.arange(3),
                                        np.array([np.nan, 4., 7.]), [None] * 3, {}, np.eye(3))}
        cfg = read(Path(__file__).with_name("webeye_gpu_20261203_config.json"))
        ev = read(Path(__file__).with_name("webeye_eval_20261203_config.json"))
        rows = [Capture("trial-a", "reader-a", "x", i * 25., labels[1 + i % 2],
                        (.15 + .15 * i, .15, 1., 25. if i else 0., 1.), True, i == 0)
                for i in range(3)]
        replaced = [replace(row, label=((99, "tampered") if i != 1 else None))
                    for i, row in enumerate(rows)]
        model = CausalTransformer(32).eval()

        def infer(captures):
            batch = make_batches(captures, states, 32)
            with torch.inference_mode():
                logits = model(batch.sensor, batch.sensor, batch.geometry, batch.candidates)[0, :3].numpy()
            base = hmm_and_spatial(captures, states, cfg, ev)[:2]
            duration, _ = duration_filter(captures, logits, states, occurrences,
                                          {"mu": 5., "sigma": .8, "slope": .3, "zipf_center": 5.}, cfg, ev)
            return logits, base, duration

        original, altered = infer(rows), infer(replaced)
        np.testing.assert_array_equal(original[0], altered[0])
        self.assertEqual(original[1:], altered[1:])


if __name__ == "__main__":
    unittest.main()
