"""Render the paired Phase 2 variants with the same Panda3D scene and actor state."""
from pathlib import Path

import numpy as np
from PIL import Image

from path3_metrics import write_json
from path3_mesh_control import H, W
from path3_s2_integrity import bind, read, seal, sha256, verify_series
from path3_v2_ground import CELL, M1
from path3_v2_material import geometry, setup
from path3_v2_surface import markings, polygons, self_check, surface

VARIANTS = ("camera", "maptr")


class PureRoad:
    def __init__(self, scene, run, poses, stems, preview_tick):
        evidence = run / "evidence" / scene
        if preview_tick is not None and (run / "smoke/evidence" / scene / "ready.json").exists():
            evidence = run / "smoke/evidence" / scene
        self.evidence = evidence
        self.vectors = run / "vectors" / scene
        self.scene = scene
        self.out = run / ("smoke/renders" if preview_tick is not None else "renders") / scene
        self.outputs = [self.out / f"{stem}.{name}.png" for stem in stems for name in VARIANTS]
        self.stats = {}
        self.stems = stems
        vector_notes = self.vectors / "notes.json"
        if preview_tick is None or vector_notes.exists():
            manifest_sha = sha256(M1 / "stage1_manifest.json")
            notes = read(vector_notes)
            assert notes["manifest_sha256"] == manifest_sha
            if preview_tick is None:
                assert set(notes["frames"]) == {f"{scene}_{stem}" for stem in stems}
        vector_paths = [self.vector_path(stem) for stem in stems]
        if preview_tick is None:
            ready = read(evidence / "input.json")
            assert ready["poses"] == sha256(poses), "Phase 1 actor poses changed"
            evidence_id = verify_series(evidence, [f"{stem}.npz" for stem in stems])
        else:
            evidence_id = {stem: sha256(evidence / f"{stem}.npz") for stem in stems}

        code = Path(__file__).parent
        bind(self.out, {
            "code": {name: sha256(code / f"path3_v2_{name}.py") for name in
                     ("ground", "surface", "material", "pure", "render", "shadow")},
            "evidence": evidence_id, "vectors": [sha256(path) for path in vector_paths],
            "vector_run": sha256(vector_notes) if preview_tick is None else None,
            "poses": sha256(poses), "resolution": [W, H], "grid_cell_m": CELL,
        })
        self.ready = (self.out / "ready.json").is_file()
        if self.ready:
            verify_series(self.out, [p.name for p in self.outputs] + ["diagnostics.json"])

    def vector_path(self, stem):
        return self.vectors / f"{self.scene}_{stem}_vectors.json"

    def setup(self, engine, chassis, chase_position):
        self_check()
        self.root, self.terrain = setup(engine, chassis, chase_position)

    def render(self, stem, frame, shadows, engine, camera, chassis, chase_position, chase_hpr):
        from panda3d.core import Vec3

        vectors = [(row["class"], row["score"], np.asarray(row["ego_xyz_m"])[:, :2])
                   for row in read(self.vector_path(stem))]
        matrix, sun = shadows.aim(frame["heading"])
        for node in (self.root, self.terrain):
            node.setShaderInput("world_to_light", matrix)
            node.setShaderInput("shadow_depth", shadows.depth)
            node.setShaderInput("sun_world", Vec3(sun))
        with np.load(self.evidence / f"{stem}.npz") as file:
            evidence = {key: file[key].astype(np.float32) for key in file.files}
        variants = {}
        for name, active_vectors in zip(VARIANTS, ([], vectors), strict=True):
            mask, supported, snap, paintable = surface(evidence, active_vectors)
            road = polygons(mask, snap)
            paint = markings(active_vectors, road, evidence["paint"], paintable)
            assert road, (self.scene, stem, name)
            patch = geometry(self.root, road, paint)
            try:
                if stem == self.stems[0] and name == VARIANTS[0]:
                    engine.graphicsEngine.renderFrame()
                pixels = camera.perceive(to_float=False, new_parent_node=chassis,
                                         position=chase_position, hpr=chase_hpr)
                assert pixels.shape == (H * 2, W * 2, 3) and pixels.dtype == np.uint8
                image = Image.fromarray(np.ascontiguousarray(pixels[..., ::-1])).resize(
                    (W, H), Image.Resampling.BOX)
                output = self.out / f"{stem}.{name}.png"
                pending = output.with_suffix(".partial")
                image.save(pending, format="PNG", compress_level=2)
                pending.replace(output)
            finally:
                patch.removeNode()
            counts = {kind: sum(entry[1] == kind for entry in paint) for kind in ("white", "yellow", "zebra")}
            variants[name] = dict(road_m2=round(sum(poly.area for poly in road), 3),
                                  supported_m2=round(float(supported.sum()) * CELL ** 2, 3),
                                  components=len(road), holes=sum(len(poly.interiors) for poly in road),
                                  supported_boundary_segments=len(snap), **counts)
        self.stats[stem] = variants
        if int(stem[1:]) % 25 == 0 or len(self.stems) == 1:
            print(self.scene, stem, variants, flush=True)

    def finish(self):
        diagnostics = self.out / "diagnostics.json"
        write_json(diagnostics, self.stats)
        seal(self.out, [*self.outputs, diagnostics])
