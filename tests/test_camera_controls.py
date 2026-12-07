"""Exercise live camera prefetch and capture using CPU tensors and an in-memory drive."""
import unittest

import numpy as np
import torch

from realitylens.runtime.controls import CameraControls


class Loader:
    def __init__(self):
        self.submitted = []

    def submit(self, tick):
        self.submitted.append(tick)
        return tick

    def get(self, tick):
        return tick


class Frontend:
    def render_chase_gpu(self, tick, composite_ego):
        return {
            "rgb_u8": torch.full((1, 1, 3), tick, dtype=torch.uint8),
            "keep": torch.full((1, 1), tick % 2 == 0, dtype=torch.bool),
        }


class CameraControlTests(unittest.TestCase):
    def test_repeated_sources_are_rendered_once_and_padded_at_the_end(self):
        schedule = [(None, None, None, t) for t in range(7)]
        for depth in (1, 8):
            with self.subTest(depth=depth):
                loader = Loader()
                controls = CameraControls(Frontend(), loader, schedule, (1, 1), "half", capture=True)
                stream = controls.prefetch(depth)
                self.assertEqual(loader.submitted, [0, 1, 3, 5, 6][:depth])
                actual = []
                for plane in controls.planes:
                    rgb, mask = plane.stack(controls.render(plane, stream))
                    actual.extend(rgb[:, 0, 0, 0].tolist())
                    self.assertEqual(mask[:, 0, 0].tolist(), [t % 2 == 0 for t in plane.sources])
                self.assertEqual(loader.submitted, [0, 1, 3, 5, 6])
                self.assertEqual(actual, [0, 1, 1, 3, 3, 5, 5, 6, 6])
                controls.expand_held_frames()
                np.testing.assert_array_equal(controls.rgb[:, 0, 0, 0], actual[:7])
