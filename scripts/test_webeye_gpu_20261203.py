import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from webeye_gpu_20261203 import (
    Batches, CausalTransformer, context_mask, enable_cuda, marginal_loss, ranges, read, train_seed,
)


class WebEyeBoundaries(unittest.TestCase):
    def test_context_uses_only_previous_thirty_one_captures(self):
        self.assertEqual(ranges(80, 32), [(0, 0, 32), (1, 32, 64), (33, 64, 80)])
        mask = context_mask(63, 32, torch.device("cpu"))
        self.assertFalse(bool(mask[31, 0]))
        self.assertTrue(bool(mask[32, 0]))
        self.assertTrue(bool(mask[31, 32]))

    def test_prediction_prefix_is_invariant_to_future_sensor_values(self):
        torch.manual_seed(17)
        model = CausalTransformer(32).eval()
        sensor = torch.randn(2, 63, 5)
        geometry = torch.randn(2, 8, 6)
        valid = torch.ones(2, 8, dtype=torch.bool)
        changed = sensor.clone()
        changed[:, 31:, :] += 100
        with torch.no_grad():
            output = model(sensor, sensor, geometry, valid)
            other = model(changed, changed, geometry, valid)
        torch.testing.assert_close(output[:, :31], other[:, :31], rtol=0, atol=0)

    def test_loss_sums_duplicate_aliases_and_ignores_unsupported(self):
        aliases = torch.tensor([[[False, True, True], [False, False, False]]])
        logits = torch.tensor([[[0., 0., 0.], [1., 0., 0.]]], requires_grad=True)
        result = marginal_loss(logits, aliases)
        torch.testing.assert_close(result, -torch.log(torch.tensor(2. / 3.)))
        result.backward()
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        torch.testing.assert_close(logits.grad[:, 1], torch.zeros(1, 3))

    @unittest.skipUnless(os.environ.get("WEBEYE_TEST_CUDA_OOM") == "1", "requires authorized CUDA test")
    def test_optimizer_update_after_oom_replays_whole_effective_batch(self):
        config = read(Path(__file__).with_name("webeye_gpu_20261203_config.json"))
        device = enable_cuda()
        torch.set_num_threads(2)
        generator = torch.Generator().manual_seed(17)
        labels = torch.zeros(4, 8, 8, dtype=torch.bool)
        labels[:, :, 3] = True
        batches = Batches(torch.rand(4, 8, 5, generator=generator),
                          torch.rand(4, 8, 6, generator=generator),
                          torch.ones(4, 8, dtype=torch.bool), labels, torch.ones(4, 8),
                          np.zeros((4, 8), dtype=np.int64))
        base = CausalTransformer.forward
        attempted_sizes = []

        def one_failure(model, *inputs):
            attempted_sizes.append(inputs[0].shape[0])
            if len(attempted_sizes) == 2:
                raise torch.cuda.OutOfMemoryError("one controlled training microbatch failure")
            return base(model, *inputs)

        normalization = [[0.] * 5, [1.] * 5]
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            expected = train_seed(dict(config, maximum_microbatch=1), "fixture", batches, normalization,
                                  device, Path(first), 17, smoke=True)
            with patch.object(CausalTransformer, "forward", one_failure):
                retried = train_seed(dict(config, maximum_microbatch=2), "fixture", batches, normalization,
                                     device, Path(second), 17, smoke=True)
            self.assertEqual(attempted_sizes, [2, 2, 1, 1, 1, 1, 4, 4])
            self.assertEqual(retried["oom_retries"], 1)
            self.assertEqual(retried["optimizer_steps"], expected["optimizer_steps"])
            self.assertEqual(retried["supervised_presentations"], expected["supervised_presentations"])
            first_weights = torch.load(Path(first) / expected["checkpoint"], weights_only=True)["weights"]
            second_weights = torch.load(Path(second) / retried["checkpoint"], weights_only=True)["weights"]
            for key in first_weights:
                torch.testing.assert_close(first_weights[key], second_weights[key], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
