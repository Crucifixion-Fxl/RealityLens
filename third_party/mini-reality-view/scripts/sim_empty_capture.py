"""Capture an empty TPV render between replay steps and restore the scene graph."""
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from panda3d.core import BitMask32
from PIL import Image


class EmptyCapture:
    def __init__(self, env, camera, view, output, scene, archive):
        self.env = env
        self.camera = camera
        self.view = view
        self.output = Path(output)
        self.archive = Path(archive) / scene if archive else None
        self.rows = {}

    def capture(self):
        cam = self.camera
        engine = self.env.engine
        parent, transform = cam.cam.getParent(), cam.cam.getTransform()
        cam.track(self.env.agent.origin, self.view["pos"], [0, self.view["pitch"], 0])
        try:
            pose = cam.cam.getTransform(engine.render)
            # Refresh the shadow and RGB buffers without advancing camera or lighting tasks.
            for _ in range(2):
                engine.graphicsEngine.renderFrame()
            assert cam.cam.getTransform(engine.render) == pose
            return np.ascontiguousarray(cam.perceive(to_float=False)[..., ::-1]), pose
        finally:
            cam.cam.reparentTo(parent)
            cam.cam.setTransform(transform)

    def save(self, tick, normal):
        ego = self.env.agent
        engine = self.env.engine
        ego_pose = ego.origin.getTransform(engine.render)
        actors = [obj.origin for obj in engine.traffic_manager.spawned_objects.values()
                  if obj is not ego and obj.origin != ego.origin]
        assert ego.origin not in actors and len(actors) == len(set(actors))
        active = [root for root in actors if not root.isStashed()]
        empty, camera_pose = self.capture_hidden(active)
        assert ego.origin.getTransform(engine.render) == ego_pose

        stem = f"t{tick:04d}"
        row = {"actors_hidden": len(active), "traffic_roots_visible_during_empty": 0,
               "changed_pixels": int(np.any(normal != empty, axis=-1).sum())}
        if self.archive:
            archive_bytes = (self.archive / f"{stem}.jpg").read_bytes()
            with BytesIO() as encoded:
                Image.fromarray(normal).save(encoded, format="JPEG", quality=95)
                row["archive_jpeg_exact"] = encoded.getvalue() == archive_bytes
                encoded.seek(0)
                archived = np.asarray(Image.open(BytesIO(archive_bytes)).convert("RGB"))
                actual = np.asarray(Image.open(encoded).convert("RGB"))
                delta = np.abs(archived.astype(np.int16) - actual)
                row["archive_max_abs_rgb"] = int(delta.max())
                row["archive_mean_abs_rgb"] = float(delta.mean())

            # A separate visibility pass isolates RGB occlusion while retaining actor shadows.
            mask = self.camera.cam.node().getCameraMask()
            shadow_only, shadow_pose = self.capture_hidden(active, mask)
            restored, restored_pose = self.capture()
            geometry = np.any(normal != shadow_only, axis=-1)
            shadow = np.any(shadow_only != empty, axis=-1)
            row.update(camera_pose_exact=camera_pose == shadow_pose == restored_pose,
                       ego_pose_exact=ego.origin.getTransform(engine.render) == ego_pose,
                       restored_rgb_exact=np.array_equal(normal, restored),
                       restored_changed_pixels=int(np.any(normal != restored, axis=-1).sum()),
                       outside_geometry_and_shadow_rgb_exact=np.array_equal(normal[~(geometry | shadow)],
                                                                            empty[~(geometry | shadow)]),
                       actor_or_disocclusion_pixels=int(geometry.sum()), shadow_pixels=int(shadow.sum()))
        path = self.output / f"{stem}.png"
        pending = path.with_suffix(".partial")
        Image.fromarray(empty).save(pending, format="PNG", compress_level=2)
        pending.replace(path)
        self.rows[tick] = row

    def capture_hidden(self, actors, mask=None):
        saved = [(root.node().getDrawShowMask(), root.node().getDrawControlMask()) for root in actors]
        try:
            for root in actors:
                if mask is None:
                    root.hide()
                else:
                    root.hide(mask)
            if mask is None:
                assert all(root.isHidden() for root in actors)
            return self.capture()
        finally:
            for root, (show, control) in zip(actors, saved, strict=True):
                node = root.node()
                node.adjustDrawMask(show & control, ~show & control, ~control & BitMask32.allOn())
                assert node.getDrawShowMask() == show and node.getDrawControlMask() == control

    def seal(self, requested):
        assert self.rows.keys() == requested
        path = self.output / "empty_capture.json"
        pending = path.with_suffix(".partial")
        pending.write_text(json.dumps(self.rows) + "\n")
        pending.replace(path)
