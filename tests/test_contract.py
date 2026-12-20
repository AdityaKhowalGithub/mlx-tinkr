import unittest
import numpy as np
from macfit import Client


class Contract(unittest.TestCase):
    def test_prediction_shape(self):
        c = Client.from_features(np.eye(2))
        for x in [[], [1, 2], [[1]], [[2, np.nan]], [[np.inf, 2]]]:
            with self.assertRaises(ValueError):
                c.probabilities(x)
        self.assertEqual(c.probabilities([[1, 2]]).shape, (1, 2))

    def test_failed_preparation_preserves_optimizer(self):
        c = Client.from_features(np.eye(2))
        job = c.prepare("sft", np.eye(2), [0, 1])
        job.step()
        with self.assertRaises(ValueError):
            c.prepare("rl", np.zeros((16385, 2)), np.zeros((16385, 2)))
        self.assertEqual(job.step()["steps"], 2)

    def test_prompt_and_rollout_repr(self):
        from macfit import Datum
        from macfit.policy import Rollout

        self.assertNotIn("private", repr(Datum("private", "private")))
        self.assertNotIn("private", repr(Rollout(("private",), (0.0,), "private")))
