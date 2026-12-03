import unittest

import numpy as np
import torch

from webeye_cuda_decode_20261203 import decode_batched, gpu_age_step, segments
from webeye_eval_20261203 import filter_step
from webeye_gpu_20261203 import Capture


class DecodeParity(unittest.TestCase):
    def test_segments_split_only_on_predictor_reset(self):
        rows = [Capture("a", "r", "s", i * 25, ("unused",), (0, 0, 0, 25, 1), True, i in {0, 3})
                for i in range(5)]
        self.assertEqual(segments(rows), [(3, 5), (0, 3)])

    def test_age_transport_matches_reference_at_heterogeneous_steps_and_overflow(self):
        random = np.random.default_rng(17)
        posterior = random.uniform(size=(3, 4, 7))
        posterior /= posterior.sum(axis=(1, 2), keepdims=True)
        hazard = random.uniform(size=posterior.shape)
        matrices = random.uniform(size=(3, 4, 4))
        matrices /= matrices.sum(axis=-1, keepdims=True)
        advances = [0, .6, 2.4]
        emissions = random.uniform(.1, 1, (3, 4))
        expected = np.stack([filter_step(posterior[i], hazard[i], matrices[i], advances[i], emissions[i])
                             for i in range(3)])
        values = [posterior, hazard, matrices, np.asarray(advances), emissions]
        actual = gpu_age_step(*(torch.from_numpy(value) for value in values))
        np.testing.assert_allclose(actual.numpy(), expected, atol=1e-15, rtol=1e-14)

    def test_oom_reduces_batch_without_losing_or_repeating_segments(self):
        attempted = []

        def kernel(chunks):
            attempted.append(len(chunks))
            if len(attempted) == 1:
                raise torch.cuda.OutOfMemoryError("controlled test failure")
            return [(np.arange(start, stop), np.arange(start, stop), np.ones(stop-start))
                    for start, stop in chunks]

        decisions, margin, info = decode_batched([(3, 5), (0, 3), (5, 6)], 6, 3, kernel, torch.device("cpu"))
        self.assertEqual(attempted, [3, 1, 1, 1])
        self.assertEqual(info["oom_retries"], 1)
        np.testing.assert_array_equal(decisions, np.arange(6))
        np.testing.assert_array_equal(margin, np.ones(6))


if __name__ == "__main__":
    unittest.main()
