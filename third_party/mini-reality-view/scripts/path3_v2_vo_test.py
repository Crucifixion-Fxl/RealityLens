"""Synthetic metric motion and reset checks for the camera-only VO."""
import unittest

import numpy as np

from mrv.camera_vo import Camera, CameraOdometry, Exposure, advance, fit_motion, rotation


class CameraOdometryTest(unittest.TestCase):
    def setUp(self):
        intrinsic = np.array([[600., 0, 400.], [0, 600., 225.], [0, 0, 1.]])
        extrinsic = np.array([[0., 0., 1., 1.], [-1., 0., 0., 0.],
                              [0., -1., 0., 1.5], [0., 0., 0., 1.]])
        self.cameras = [Camera(intrinsic, extrinsic.copy()) for _ in range(2)]
        self.cameras[1].camera_to_ego[1, 3] = .5

    def test_ground_and_asynchronous_motion(self):
        rng = np.random.default_rng(3)
        previous = rng.uniform([6, -3], [16, 3], size=(150, 2))
        ratios = np.repeat((.833, 1.667), 75)
        ids = np.repeat((0, 1), 75)
        dx, dy, yaw = 1.1, -.13, -.035
        pose = np.array([dx, dy, yaw])
        # Two exposure intervals sample the same arc around a fixed turn center.
        center = np.linalg.solve(np.eye(2) - rotation(yaw), pose[:2])
        current = center + (rotation(-yaw * ratios) @ (previous - center)[..., None])[..., 0]
        pixels = []
        for camera, group in zip(self.cameras, (slice(0, 75), slice(75, 150))):
            uv, _ = camera.project(np.c_[current[group], np.zeros(75)])
            xy, valid = camera.ground(uv)
            self.assertTrue(valid.all())
            np.testing.assert_allclose(xy, current[group], atol=1e-10)
            pixels.extend(uv)
        current[::6] += [1., -.65]
        recovered, stats = fit_motion(previous, current, ratios, ids, np.array(pixels), self.cameras)
        self.assertEqual(stats["gate"], "ok")
        self.assertEqual(stats["inliers"], 125)
        np.testing.assert_allclose(recovered, pose, atol=1e-5)
        np.testing.assert_allclose(advance([0., 0., np.pi / 2], pose), [-dy, dx, np.pi / 2 + yaw])

    def test_timestamp_jump_updates_anchor(self):
        vo = CameraOdometry(self.cameras)
        gray = np.zeros((40, 40), dtype=np.uint8)
        mask = np.ones_like(gray, dtype=bool)
        for t, expected in ((10, "start"), (300_010, "timestamp"), (400_010, "tracks")):
            estimate, stats = vo.update(t, [Exposure(gray, t, mask)] * 2)
            self.assertIsNone(estimate)
            self.assertEqual(stats["gate"], expected)
        vo.reset()
        self.assertEqual(vo.update(800_010, [Exposure(gray, 800_010, mask)] * 2)[1]["gate"], "start")


if __name__ == "__main__":
    unittest.main()
