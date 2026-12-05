"""CPU regressions for fast chase export and shared-source view culls."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import ffgs_chase as chase
import ffgs_fast as fast


class FastExportTest(unittest.TestCase):
    def test_export_cli_roundtrip(self):
        scene = "scene-0468"
        timeline = {"ticks": torch.tensor([4, 5, 6, 10, 11, 12, 15, 16]),
                    "ok": torch.tensor([False, True, True, True, True, True, True, True]),
                    "hard": torch.tensor([False, False, True, False, False, False, False, False])}
        accepted = timeline["ok"] & ~timeline["hard"]
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            root = Path(folder)
            keys = root / scene
            keys.mkdir()
            ticks = timeline["ticks"][accepted].tolist()
            for tick in ticks:
                (keys / f"t{tick:04d}.jpg").touch()
            path = root / f"{scene}_s0.pt"
            torch.save(timeline, path)

            # Stub the CUDA/model/data boundary while running the real CLI, timeline,
            # calibration handoff, frame loop, atomic save, and reload on CPU.
            sf = Mock(chase=object(), order=chase.CAMS, wh=(512, 288), intrinsics=np.eye(3))
            loader = Mock(decoder="pil")
            source = Mock(is_cuda=True, shape=(6, 3, 900, 1600))
            loader.submit.return_value.result.return_value = source, [(1600, 900)] * 6
            renderer = Mock()
            renderer.tick.side_effect = [
                (torch.full((3, 288, 512), tick, dtype=torch.uint8), torch.full((288, 512), tick / 20))
                for tick in ticks
            ]
            replacements = (
                ("ffgs_chase.BASE", root), ("ffgs_chase.KEYS", root),
                ("ffgs_chase.SingleFrame", Mock(return_value=sf)),
                ("ffgs_chase.CameraTables", Mock(return_value=Mock(sample_data=[]))),
                ("ffgs_chase.manifest_rows", Mock(return_value={scene: dict.fromkeys(ticks)})),
                ("ffgs_chase.tick_geometry", Mock(return_value=(list(chase.CAMS), np.eye(3), np.eye(4)))),
                ("subprocess.check_output", Mock(return_value=chase.PIN)),
                ("torch.cuda.get_device_name", Mock(return_value="mock device")),
            )
            for name, value in replacements:
                stack.enter_context(patch(name, value))
            stack.enter_context(patch.object(fast, "FrameLoader", return_value=loader))
            stack.enter_context(patch.object(fast, "FastFrontEnd", return_value=renderer))
            calibration = stack.enter_context(patch.object(fast, "calibrate_voxel_tf32", return_value=(False, {False: 0})))
            out = root / "out"
            stack.enter_context(patch.object(sys, "argv", ["ffgs_fast.py", "--out", str(out),
                                                           "--drives", scene, "--decoder", "pil"]))
            fast.main()

            got = torch.load(out / "rgb" / path.name, map_location="cpu")
            self.assertEqual(calibration.call_count, 1)
            self.assertIs(calibration.call_args[0][3], source)
            self.assertTrue(torch.equal(got["ticks"], timeline["ticks"]))
            self.assertEqual(tuple(got["rgb"].shape), (len(accepted), 3, 288, 512))
            self.assertEqual(got["rgb"][:, 0, 0, 0].tolist(), [0, 5, 0, 10, 11, 12, 15, 16])
            torch.testing.assert_close(got["alpha"][:, 0, 0], torch.tensor([0, .25, 0, .5, .55, .6, .75, .8]))
            timing = json.loads((out / "timing.json").read_text())["drives"][scene]
            self.assertEqual(timing["frames"], len(ticks))
            self.assertEqual(timing["placement_ticks"], [5, 10, 15])

            for bad in ({"swap_from": 1}, {"src_ticks": timeline["ticks"] + 1}):
                torch.save(dict(timeline, **bad), path)
                renderer.reset_mock()
                with self.assertRaisesRegex(ValueError, "unswapped timeline"):
                    fast.main()
                renderer.tick.assert_not_called()

    def test_cull_same_maps_for_chase_and_target(self):
        front = fast.FastFrontEnd.__new__(fast.FastFrontEnd)
        front.clock = None
        front.sf = Mock(chase=(None, None, None, None, torch.tensor([-7.5, 0, 1.])))
        target = (None, None, None, None, torch.tensor([10., 0, 1.]))
        xyz = torch.tensor([[-7.5, 0, 1], [-4., 0, 1], [10., 0, 1], [11.5, 0, 1], [15., 0, 1],
                            [20., 0, 1], [25., 0, 1]])
        maps = {"xyz": xyz, "valid": torch.tensor([True] * 6 + [False]),
                "ego": torch.tensor([False] * 4 + [True, False, True]),
                "faint": torch.tensor([False] * 5 + [True, False]),
                "rot": torch.zeros(1, 4, 7), "scale": torch.zeros(1, 3, 7), "opacity": torch.zeros(1, 1, 7),
                "sh": torch.zeros(1, 3 * fast.SH_COEFFS, 7)}
        common = front.gather_common(maps)
        for view, indices, tail in ((front.sf.chase, [2, 3], 1), (target, [0, 1, 3], 0), (front.sf.chase, [2, 3], 1)):
            paired = front.cull_view(common, view)
            counts = front.cull_stats()
            single = front.gather(maps, view)
            torch.testing.assert_close(paired[0], xyz[indices])
            for left, right in zip(paired, single):
                torch.testing.assert_close(left, right)
            self.assertEqual(counts, front.cull_stats())
            self.assertEqual(counts, dict(kept=len(indices), ego=1, lens=1, faint=1, tail=tail))

    def test_calibration_respects_tf32_opt_out(self):
        depth = torch.ones(6, 1, 1, 1)
        sf = Mock()
        sf.predict.return_value = None, {("cam", c): {("depth", 0, 0): depth[c:c + 1]} for c in range(6)}
        with fast.cudnn_tf32(False), patch.object(fast, "FastFrontEnd") as frontend:
            frontend.return_value.network.return_value = {"depth": depth}
            chosen, errors = fast.calibrate_voxel_tf32(sf, Path("."), ([], np.eye(3), np.eye(4)), depth)
        frontend.assert_called_once_with(sf, voxel_tf32=False)
        self.assertFalse(chosen)
        self.assertEqual(errors, {False: 0.0})


if __name__ == "__main__":
    unittest.main()
