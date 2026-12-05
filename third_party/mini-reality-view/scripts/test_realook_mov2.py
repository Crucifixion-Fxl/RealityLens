"""CPU checks for native pair packing and moving/static selection."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

import realook_carft as carft
import realook_mov as mov
from mrv.nusc import CAMS


class NativePairTest(unittest.TestCase):
    def test_recorded_front_and_rear_pack(self):
        import torch

        class Dataset:
            def __init__(self):
                self.exposures = {}

            def get(self, table, token):
                return self.exposures[token] if table == "sample_data" else {"scene_token": "test-scene"}

            def add(self, token, timestamp, camera):
                self.exposures[token] = dict(token=token, timestamp=timestamp, channel=camera,
                                             sample_token="sample")
                return token

        shape = (carft.FRAMES, carft.H, carft.W)
        data = dict(rgb=np.full((*shape, 3), 200, np.uint8), target=np.zeros((*shape, 3), np.uint8),
                    alpha=np.full(shape, 255, np.uint8), chase_alpha=np.zeros(shape, np.uint8),
                    moving=np.zeros(shape, bool))
        for camera, short, sign in (("CAM_FRONT", "front", 1), ("CAM_BACK", "back", -1)):
            with self.subTest(camera=camera):
                nusc = Dataset()
                clip = f"scene-test_{short}_000"
                delta = sign * 2_000_000
                stamps = range(3_000_000, 3_000_000 + carft.FRAMES * 80_000, 80_000)
                targets, rigs = [], []
                for i, stamp in enumerate(stamps):
                    targets.append(nusc.add(f"target-{i}", stamp, camera))
                    rigs.append({c: nusc.add(f"{c}-{i}", stamp + delta + (75_000 if c == "CAM_BACK" else 0), c)
                                 for c in CAMS})
                meta = dict(version="pairs2-v1", clip=clip, scene="scene-test", cam=camera, wh=list(carft.WH),
                            start=0, sign=sign, delta_us=abs(delta), delta_s=delta / 1e6, targets=targets, rigs=rigs,
                            max_sync_s=.10)
                with self.assertRaisesRegex(ValueError, "invalid source rig"):
                    mov.pair_frames(nusc, {"token": "test-scene"}, dict(meta, max_sync_s=.06), clip)
                channel, exposures, source_rigs = mov.pair_frames(nusc, {"token": "test-scene"}, meta, clip)
                self.assertEqual(channel, camera)
                self.assertEqual([sd["token"] for sd in exposures], targets)
                self.assertEqual([sd["token"] for sd in source_rigs[0]], [rigs[0][c] for c in CAMS])
                pair = mov.pair_arrays(data, meta)
                self.assertIs(pair["target"], data["target"])
                motion = dict(redraw=np.zeros(shape, bool), valid=np.zeros(shape, bool),
                              hint=np.zeros_like(pair["rgb"]))
                motion["redraw"][0, 0, :2] = True
                motion["valid"][0, 0, 0] = True
                inputs = carft.moving_inputs(pair, {"car": np.zeros(shape, bool)}, motion, False, 0)
                video, mask = carft.probe.three_zone_video_mask(*inputs)
                self.assertEqual(tuple(video.shape), (1, 3, *shape))
                torch.testing.assert_close(video[0, :, 0, 0, 0], torch.full((3,), -1.0))
                torch.testing.assert_close(video[0, :, 0, 0, 1], torch.zeros(3))
                self.assertEqual(mask[0, 0, 0, 0, :3].tolist(), [1., 1., 0.])


class VehicleEvidenceTest(unittest.TestCase):
    def test_signed_interval_cannot_make_tiny_motion_eligible(self):
        base = dict(static=False, bracketed=True, visibility=4, lidar_pts=10)
        source = {"car": (SimpleNamespace(center=np.array([10., 0., 1.])), base, .3)}
        target = {"car": (SimpleNamespace(center=np.array([10.1, 0., 1.]), name="vehicle.car"), base, .3)}
        for dt in (2.0, -2.0):
            self.assertEqual(list(mov.candidates(source, target, dt)), [])

    def test_road_return_cannot_supply_foreground_depth(self):
        k = np.array([[500., 0., 416.], [0., 500., 240.], [0., 0., 1.]])
        ego_to_cam = np.array([[0., -1., 0., 0.], [0., 0., -1., 1.5],
                               [1., 0., 0., 0.], [0., 0., 0., 1.]])
        pose = dict(x=10., y=0., yaw=0., w=2., l=4., h=1.5, zb=0.)
        ids, _ = carft.pinhole_instance_map([carft.probe.pose_corners(pose, "detected")], ego_to_cam, k)
        boxes = {"car": (SimpleNamespace(wlh=np.array([2., 4., 1.5])), pose, .5)}
        lidar = np.array([[10., 0., .05], [10., 0., .8]])
        _, x, y, _ = carft.view_points(lidar, ego_to_cam, k)
        foreground = mov.foreground_depth(boxes, ["car"], {"car": ids == 0}, lidar, ego_to_cam, k)["car"]
        self.assertTrue(np.isinf(foreground[y[0], x[0]]))
        self.assertEqual(foreground[y[1], x[1]], 10.)


class CombinationTest(unittest.TestCase):
    def test_selection_uses_union_and_preserves_unresolved_cells(self):
        a = argparse.Namespace(static_weight=2.5, min_high_cells=133, min_high_slots=3,
                               box_dilate_px=0, seed=0, mesh_share=.5, old_share=0.)
        static = np.ones((5, 8, 8), np.float32)
        static[:2] = a.static_weight
        shape = (carft.FRAMES, 64, 64)
        motion = dict(weight=np.ones_like(static)[None, None], blocked=np.zeros(shape, bool))
        motion["weight"][0, 0, :3, :2, :] = a.static_weight
        motion["blocked"][5, 0, 0] = True
        zones = dict(weight=static, poses="[[]," + ",".join(["[]"] * 16) + "]",
                     ids=np.full(shape, -1), car=np.zeros(shape, bool))
        combined, strong = carft.combined_moving(a, zones, motion, {"accepted_instances": [[]] * carft.FRAMES})
        self.assertEqual(combined[2, 0, 0], 0)
        self.assertFalse(strong[2, 0, 0])
        self.assertFalse(carft.eligible(carft.weight_support(static, a), a))
        self.assertFalse(carft.eligible(carft.weight_support(motion["weight"][0, 0], a), a))
        stats = dict(carft.weight_support(combined, a), clip="test", moving_splat=True)
        self.assertTrue(carft.eligible(stats, a))
        self.assertEqual(carft.choose([stats], [], a), ([("test", "moving_splat")], []))


class IdentityTest(unittest.TestCase):
    def test_moving_identity_binds_source_and_rejects_stale_warp(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = argparse.Namespace(root=root, old_cache=root / "old", pairs=root / "pairs",
                                   moving_examples=root / "examples", static_weight=2.5,
                                   box_dilate_px=8.33, min_colour_px=80)
            for path in (a.pairs, a.moving_examples, root / "zones"):
                path.mkdir()
            clip = "scene-test_back_000"
            pair = a.pairs / f"{clip}.npz"
            pair.write_bytes(b"test pair")
            pair_sha = carft.probe.sha256_file(pair)
            np.savez(root / "zones" / pair.name, meta=json.dumps(dict(
                native=True, settings=carft.zone_settings(a), pair_sha256=pair_sha)))
            example = a.moving_examples / pair.name
            meta = dict(clip=clip, input_sha256=pair_sha, warp_code=mov.warp_code(), warp_settings=mov.warp_settings())
            np.savez(example, meta=json.dumps(meta), version=1)
            first = carft.example_identity(a, clip, "moving_splat", "test-code")
            self.assertEqual(first["pair_sha256"], pair_sha)
            self.assertEqual(first["hole_augmented"], mov.coverage_choice(clip))
            self.assertEqual(first["warp_settings"], meta["warp_settings"])
            np.savez(example, meta=json.dumps(meta), version=2)
            second = carft.example_identity(a, clip, "moving_splat", "test-code")
            self.assertNotEqual(first["moving_sha256"], second["moving_sha256"])
            np.savez(example, meta=json.dumps(dict(meta, warp_code="old")))
            with self.assertRaisesRegex(SystemExit, "stale moving example"):
                carft.example_identity(a, clip, "moving_splat", "test-code")


if __name__ == "__main__":
    unittest.main()
