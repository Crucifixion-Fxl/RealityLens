"""Render uncropped ego-local TPV meshes from causal camera detections and road paint."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

M1 = Path("runs/path3_m1")
SEALED = Path("runs/path3_s2/val-sealed")
RAW_MESH = Path("runs/path3_mesh_val")
TRAIN = Path("runs/path3_s2/train")
RUN = Path(os.environ.get("PATH3_MESH_ROOT", RAW_MESH))
W, H = 512, 288
CHASSIS_HEIGHT = .537
CHASE_POSITION = (0, -7.5, 2.4)
CHASE_HPR = (0, -8, 0)
FOREGROUND = "mrv-visible-foreground"
ASSET = {"car": "car", "truck": "truck", "trailer": "truck", "construction_vehicle": "truck",
         "bus": "bus", "pedestrian": "pedestrian", "bicycle": "bike", "motorcycle": "bike",
         "traffic_cone": "cone", "barrier": "barrier"}
VEHICLES = {"car", "truck", "bus"}
VEHICLE_SIZES = ("s", "m", "l", "xl")
SIZE_BOUNDARIES = (4.0, 5.2, 6.2)
MAX_AGE = 6
RENDER_AGE = 2


def vehicle_size(length):
    return VEHICLE_SIZES[sum(length > boundary for boundary in SIZE_BOUNDARIES)]


def angle_delta(angle, reference):
    return (angle - reference + math.pi) % (2 * math.pi) - math.pi


def adaptive_gain(residual, low, high, minimum, maximum):
    weight = float(np.clip((residual - low) / (high - low), 0., 1.))
    return minimum + (maximum - minimum) * weight ** 2 * (3 - 2 * weight)


@dataclass
class Observation:
    asset: str
    xy: np.ndarray
    yaw: float
    size: tuple
    velocity: np.ndarray


@dataclass
class Track:
    id: int
    tick: int
    detection: Observation
    xy: np.ndarray
    yaw: float
    velocity: np.ndarray
    model: str
    hits: int = 1
    lengths: list[float] = field(default_factory=list)
    pending_model: str | None = None
    model_hits: int = 0
    pending_yaw: float | None = None

    def predict(self, tick):
        # Keep the one-tick forecast at full speed, then damp each extra step in an occlusion.
        horizon = (1 - .8 ** (tick - self.tick)) / (1 - .8)
        return self.xy + self.velocity * (horizon / 10)

    def pose(self, xy=None):
        return [self.model, *(self.xy if xy is None else xy), self.yaw, *self.detection.size]

    def update(self, tick, detection, forecast):
        gap = tick - self.tick
        relative_velocity = (detection.xy - self.detection.xy) * (10 / gap)
        speed = np.linalg.norm(relative_velocity)
        observation_velocity = relative_velocity * min(1., 45 / max(speed, 1e-6))
        self.velocity = .5 * observation_velocity + .5 * self.velocity
        residual = detection.xy - forecast
        self.xy = forecast + adaptive_gain(np.linalg.norm(residual), .5, 1.8, .45, .85) * residual

        angle = angle_delta(detection.yaw, self.yaw)
        if self.hits >= 2 and abs(angle) > math.radians(120):
            if gap == 1 and self.pending_yaw is not None and abs(
                    angle_delta(detection.yaw, self.pending_yaw)) <= math.radians(30):
                self.yaw = detection.yaw
                self.pending_yaw = None
            else:
                self.pending_yaw = detection.yaw
        else:
            self.yaw += adaptive_gain(abs(angle), math.radians(12), math.radians(30), .22, .75) * angle
            self.pending_yaw = None

        if self.lengths:
            self.lengths.append(detection.size[1])
            length = median(self.lengths)
            index = VEHICLE_SIZES.index(self.model)
            lower = sum(length > boundary - .45 for boundary in SIZE_BOUNDARIES)
            upper = sum(length >= boundary + .45 for boundary in SIZE_BOUNDARIES)
            candidate = VEHICLE_SIZES[min(lower, max(index, upper))]
            if candidate == self.model:
                self.pending_model, self.model_hits = None, 0
            else:
                consecutive = gap == 1 and candidate == self.pending_model
                self.model_hits = self.model_hits + 1 if consecutive else 1
                self.pending_model = candidate
                if self.hits >= 2 and self.model_hits >= 3:
                    self.model, self.pending_model, self.model_hits = candidate, None, 0

        self.tick, self.detection = tick, detection
        self.hits += 1


def track_frames(ticks):
    """Associate in the moving ego frame, using observed relative motion after association."""
    tracks = []
    next_id = 0
    for tick, detections in ticks:
        tracks = [p for p in tracks if 0 < tick - p.tick <= MAX_AGE + 1]
        forecast = [p.predict(tick) for p in tracks]
        matches = {}
        if tracks and detections:
            cost = cdist(forecast, [d.xy for d in detections])
            gate = np.array([3.0 + (tick - p.tick - 1) * 1.2 for p in tracks])
            same_asset = np.equal.outer([p.detection.asset for p in tracks], [d.asset for d in detections])
            eligible = same_asset & (cost <= gate[:, None])
            for i, j in zip(*linear_sum_assignment(np.where(eligible, cost, 1e6))):
                if eligible[i, j]:
                    matches[j] = i
        current = []
        for j, detection in enumerate(detections):
            if j in matches:
                i = matches[j]
                track = tracks[i]
                track.update(tick, detection, forecast[i])
            else:
                lengths = [detection.size[1]] if detection.asset in VEHICLES else []
                model = vehicle_size(lengths[0]) if lengths else detection.asset
                track = Track(next_id, tick, detection, detection.xy, detection.yaw, detection.velocity,
                              model, lengths=lengths)
                next_id += 1
            current.append(track)
        used = set(matches.values())
        missing = [p for i, p in enumerate(tracks) if i not in used and tick - p.tick <= MAX_AGE]
        yield tick, current, missing
        tracks = current + missing


def smooth(ticks, *, hold_missing=True):
    for tick, current, missing in track_frames(ticks):
        holds = [p.pose(p.predict(tick)) for p in missing
                 if hold_missing and p.hits >= 2 and tick - p.tick <= RENDER_AGE]
        yield tick, [p.pose() for p in current] + holds


def observation_stream(scene, *, training=False):
    from pyquaternion import Quaternion
    from mrv.carmap import box_corners_ego
    from path3_control import detections

    rows = read((TRAIN if training else SEALED) / "stage1_manifest.json")[scene]
    boxes = read((Path("runs/path3_train") if training else M1) / f"{scene}-boxes.json")

    ticks = [r["tick"] for r in rows]
    assert ticks == list(range(ticks[0], ticks[-1] + 1)) and ticks[0] in (0, 1)
    for row in rows:
        t = row["tick"]
        frame = boxes[f"{scene}/t{t:04d}"]
        assert frame["t_us"] == row["t_us"]
        r, trans = frame["lidar2ego_r"], frame["lidar2ego_t"]
        rotation = Quaternion(r).rotation_matrix
        items = []
        for box, _, label in detections(frame):
            if label not in ASSET:
                raise ValueError(f"Unknown BEVFormer class {label}")
            corners, yaw, _ = box_corners_ego(box, r, trans, conv=frame.get("yaw_conv", "mmdet3d"))
            velocity = (rotation @ np.r_[box[7:9], 0])[:2]
            speed = np.linalg.norm(velocity)
            velocity *= min(1., 40 / max(speed, 1e-6))
            items.append(Observation(ASSET[label], corners[:4, :2].mean(0), yaw, tuple(box[3:6]), velocity))
        yield t, items


def prepare(scene, *, training=False):
    from path3_metrics import write_json

    observations = observation_stream(scene, training=training)
    write_json(RUN / "poses" / f"{scene}.json", dict(smooth(observations, hold_missing=not training)))


def read(path):
    return json.loads(path.read_text())


def self_test():
    def sample(x, yaw=0., length=5.15):
        return Observation("car", np.array([x, 0]), yaw, (2, length, 1.5), np.array([10., 0.]))

    stream = [(0, [sample(31., 3.1)]), (1, [sample(32., -3.1)])]
    stream += [(tick, []) for tick in range(2, 6)]
    stream += [(6, [sample(37., -3.1, 6.4)])]
    result = dict(smooth(stream))
    for i, (tick, _) in enumerate(stream, 1):
        assert dict(smooth(stream[:i]))[tick] == result[tick]
    assert result[1][0][1] == 32 and abs(angle_delta(result[1][0][3], math.pi)) < .05
    assert result[2][0][1] == 33 and result[3] and not result[4] and not result[5]
    ids = [(tracks[0].id, tracks[0].model, tracks[0].hits) for _, tracks, _ in track_frames(stream) if tracks]
    assert ids == [(0, "m", 1), (0, "m", 2), (0, "m", 3)]
    sealed = dict(smooth(stream, hold_missing=False))
    assert all(len(sealed[t]) == len(detections) for t, detections in stream)
    assert not dict(smooth([(0, [sample(31.)]), (1, [])]))[1]

    oscillating = [(t, [sample(30. + t, length=5.15 + .10 * (t % 2))]) for t in range(20)]
    assert {poses[0][0] for _, poses in smooth(oscillating)} == {"m"}
    sustained = [(t, [sample(30. + t, length=5.15 if t < 2 else 5.9)]) for t in range(8)]
    assert [poses[0][0] for _, poses in smooth(sustained)] == ["m"] * 6 + ["l"] * 2

    headings = (0., 0., math.pi, 0., math.pi, math.pi, math.pi)
    turns = [(t, [sample(30. + t, yaw)]) for t, yaw in enumerate(headings)]
    assert [poses[0][3] for _, poses in smooth(turns)] == [0.] * 5 + [math.pi] * 2
    assert [vehicle_size(length) for length in (4., 4.01, 5.2, 5.21, 6.2, 6.21)] == [
        "s", "m", "m", "l", "l", "xl"]


def ground_card(parent, name, extent, z):
    from panda3d.core import CardMaker

    card = CardMaker(name)
    card.setFrame(-extent, extent, -extent, extent)
    node = parent.attachNewNode(card.generate())
    node.setP(-90)
    node.setZ(z)
    node.setTwoSided(True)
    return node


def load_models(engine, chassis):
    from direct.actor.Actor import Actor
    from metadrive.engine.asset_loader import AssetLoader
    from metadrive.component.vehicle.vehicle_type import DefaultVehicle, vehicle_type
    from types import SimpleNamespace

    def asset(path):
        return AssetLoader.file_path("models", *path.split("/"))

    def vehicle(cls, *, ego=False):
        model_path = cls.path
        if isinstance(model_path, property):
            model_path = model_path.__get__(SimpleNamespace(use_render_pipeline=engine.use_render_pipeline))
        path, scale, offset, hpr = model_path
        root = (chassis if ego else engine.render).attachNewNode(cls.__name__)
        body = engine.loader.loadModel(asset(path))
        body.reparentTo(root)
        body.setPos(*offset)
        body.setHpr(*hpr)
        body.setScale(*scale)
        for front, axle in ((True, cls.FRONT_WHEELBASE), (False, -cls.REAR_WHEELBASE)):
            end = "front" if front else "back"
            for side in (1, -1):
                wheel = engine.loader.loadModel(asset(f"{path.split('/')[0]}/right_tire_{end}.gltf"))
                wheel.reparentTo(root)
                wheel.setPos(side * cls.LATERAL_TIRE_TO_CENTER, axle, cls.TIRE_RADIUS)
                wheel.setSx(side * getattr(cls, "TIRE_MODEL_CORRECT", 1))
                wheel.setTwoSided(True)
        if ego:
            # The chase camera is attached to the chassis origin in the keys.
            body.setZ(offset[2] - cls.TIRE_RADIUS - cls.CHASSIS_TO_WHEEL_AXIS)
            for wheel in list(root.getChildren())[1:]:
                wheel.setZ(-cls.CHASSIS_TO_WHEEL_AXIS)
        else:
            low, _ = root.getTightBounds()
            for node in root.getChildren():
                node.setZ(node.getZ() - low.z)
        return root

    def prop(path, scale, heading=0, actor=False):
        root = engine.render.attachNewNode(path)
        model = Actor(asset(path)) if actor else engine.loader.loadModel(asset(path))
        model.reparentTo(root)
        if actor and model.getAnimNames():
            model.pose(model.getAnimNames()[0], 0)
            model.update()
        model.setScale(*scale)
        model.setH(heading)
        low, _ = root.getTightBounds()
        model.setZ(-low.z)
        return root

    models = {
        **{size: vehicle(vehicle_type[size]) for size in ("s", "m", "l", "xl")},
        "pedestrian": prop("pedestrian/scene.gltf", (.01, .01, .01), 90, actor=True),
        "bike": prop("bicycle/scene.gltf", (.15, .15, .15)),
        "cone": prop("traffic_cone/scene.gltf", (.02, .02, .025)),
        "barrier": prop("barrier/scene.gltf", (.7, .7, .7), -90),
    }
    return models, vehicle(DefaultVehicle, ego=True)


def matte_pass(engine, camera, ego, ego_mask, scale, wh=(W, H)):
    """Replay the beauty pass's visibility with a binary foreground color at each sample."""
    from metadrive.constants import Semantics
    from panda3d.core import Camera, ColorWriteAttrib, CullBinAttrib, RenderState, Shader, ShaderAttrib, Texture

    width, height = wh[0] * scale, wh[1] * scale
    tex = Texture("foreground coverage")
    buffer = engine.win.makeTextureBuffer("foreground coverage", width, height, tex, to_ram=True)
    buffer.setClearColor((0, 0, 0, 1))
    buffer.setClearColorActive(True)
    buffer.setClearDepthActive(True)
    shader = Shader.make(Shader.SL_GLSL, vertex="""#version 130
        uniform mat4 p3d_ModelViewProjectionMatrix;
        in vec4 p3d_Vertex;
        void main() { gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex; }
        """, fragment="""#version 130
        out vec4 color;
        void main() { color = vec4(1); }
        """)
    # Background geometry populates depth first, including the terrain shader's displaced surface.
    background = RenderState.make(ColorWriteAttrib.make(ColorWriteAttrib.C_off),
                                  CullBinAttrib.make("fixed", 0), 1000)
    foreground = RenderState.make(ColorWriteAttrib.make(ColorWriteAttrib.C_all),
                                  CullBinAttrib.make("fixed", 1), ShaderAttrib.make(shader), 1001)
    original = camera.cam.node()
    tag = original.getTagStateKey()
    ego.setTag(tag, FOREGROUND)
    for order, mask in enumerate((original.getCameraMask(), ego_mask)):
        view = Camera("mesh coverage")
        view.setLens(camera.lens)
        view.setScene(engine.render)
        view.setCameraMask(mask)
        view.setInitialState(background)
        view.setTagStateKey(tag)
        view.setTagState(Semantics.TERRAIN.label, original.getTagState(Semantics.TERRAIN.label))
        view.setTagState(FOREGROUND, foreground)
        region = buffer.makeDisplayRegion()
        region.setSort(order)
        region.setClearDepthActive(True)
        region.setClearDepth(1)
        region.setCamera(camera.cam.attachNewNode(view))
    return tex, tag


def resolve_foreground(rgb, coverage, scale, wh=(W, H), require_bottom=True):
    """require_bottom: the key camera (2.4 m above the chassis) always sees the ego reach the bottom centre. The ego-only
    sprite render (render_ego) passes False and finds the car against its projected box instead."""
    width, height = wh
    pixels = rgb.reshape(height, scale, width, scale, 3).astype(np.uint16)
    visible = coverage.reshape(height, scale, width, scale)
    samples = scale ** 2
    counts = visible.sum(axis=(1, 3), dtype=np.uint16)
    totals = pixels.sum(axis=(1, 3), dtype=np.uint16)
    raw = ((totals + samples // 2) // samples).astype(np.uint8)
    # Store unmixed mesh RGB at partially covered pixels for a clean later composite.
    foreground = (pixels * visible[..., None]).sum(axis=(1, 3), dtype=np.uint16)
    divisor = counts[..., None].clip(1)
    edge = ((foreground + divisor // 2) // divisor).astype(np.uint8)
    edge[(counts == 0) | (counts == samples)] = 0
    editable = 255 - ((255 * counts + samples // 2) // samples).astype(np.uint8)
    if require_bottom:
        assert np.any(editable[-1, width // 2 - 10:width // 2 + 10] == 0), "Ego must reach bottom edge"
    return raw, np.dstack((edge, editable))


def render(scene, preview_tick, *, hybrid=False, training=False, road_input=None):
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.engine.engine_utils import close_engine, get_engine, initialize_engine
    from metadrive.envs.scenario_env import ScenarioEnv
    from panda3d.core import BitMask32, Camera, Shader, Texture, loadPrcFileData
    from PIL import Image
    from path3_s2_integrity import bind, seal, sha256, verify_series

    loadPrcFileData("", "load-display p3headlessgl")
    scale = 2 if hybrid else 1
    if road_input is None:
        road_input = (TRAIN / "road-sealed" if training else RAW_MESH / "road") if hybrid else RUN / "road"
    poses_path = RUN / "poses" / f"{scene}.json"
    poses = read(poses_path)
    requested = [str(preview_tick)] if preview_tick is not None else list(poses)
    controls = RUN / ("train" if training else "val-sealed") / "controls" if hybrid else RUN / "controls"
    out = (RUN / "geometry" if preview_tick is not None else controls) / scene
    stems = [f"t{int(t):04d}" for t in requested]
    files = [out / f"{stem}{suffix}.png" for stem in stems for suffix in ("", ".matte")]
    if hybrid and preview_tick is None:
        bind(out, {"renderer": sha256(Path(__file__)), "poses": sha256(poses_path), "training": training,
                   "road": [sha256(road_input / scene / f"{stem}.png") for stem in stems]})
        if (out / "ready.json").is_file():
            verify_series(out, [p.name for p in files])
            return
    out.mkdir(parents=True, exist_ok=True)
    env = ScenarioEnv(dict(use_render=False, image_observation=True, norm_pixel=False,
                           sensors={"rgb": (RGBCamera, W * scale, H * scale)}, vehicle_config=dict(image_source="rgb"),
                           use_mesh_terrain=False, log_level=50))
    # Initialize the key renderer's engine and sensor without creating scenario managers or stepping physics.
    initialize_engine(env.config)
    engine = get_engine()
    try:
        camera = engine.get_sensor("rgb")
        camera.lens.setFov(60, 2 * math.degrees(math.atan(math.tan(math.radians(30)) * H / W)))
        camera.lens.setNear(.2)
        chassis = engine.render.attachNewNode("level ego chassis")
        chassis.setZ(CHASSIS_HEIGHT)
        camera.track(chassis, CHASE_POSITION, CHASE_HPR)

        terrain = engine.terrain
        # The road is flat throughout the detector range. Keep the installed terrain heightfield beyond it.
        axis = np.arange(terrain._heightmap_size) - terrain._heightmap_size // 2
        flat = np.hypot(axis[:, None], axis[None, :]) <= 100
        terrain.get_drivable_region = lambda _: flat[..., None]
        terrain.get_terrain_semantics = lambda _: bytes(terrain.semantic_tex.getExpectedRamImageSize())
        terrain.reset((0, 0))
        terrain.origin.setZ(terrain.origin.getZ() - .025)

        road = ground_card(engine.render, "SegFormer ground", 75, 0)
        tex = Texture("SegFormer ground RGB")
        tex.setup2dTexture(W, H, Texture.T_unsigned_byte, Texture.F_srgb_alpha)
        road.setShader(Shader.make(
            Shader.SL_GLSL,
            vertex="""#version 130
                uniform mat4 p3d_ModelViewProjectionMatrix;
                in vec4 p3d_Vertex;
                void main() { gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex; }
            """,
            fragment="""#version 130
                uniform sampler2D road_rgb;
                uniform float render_scale;
                out vec4 color;
                void main() {
                    vec4 sample_rgb = texelFetch(road_rgb, ivec2(gl_FragCoord.xy / render_scale), 0);
                    if (sample_rgb.a < 0.5) discard;
                    color = vec4(sample_rgb.rgb, 1);
                }
            """), 10)
        road.setShaderInput("road_rgb", tex)
        road.setShaderInput("render_scale", float(scale))
        models, ego = load_models(engine, chassis)
        # Preserve the key-relative bumper over the ground while depth-testing all ego parts.
        ego_mask = BitMask32.bit(20)
        for node in engine.render.getChildren():
            if node != chassis:
                node.hide(ego_mask)
        ego.hide(camera.cam.node().getCameraMask())
        ego_camera = Camera("ego foreground")
        ego_camera.setLens(camera.lens)
        ego_camera.setScene(engine.render)
        ego_camera.setCameraMask(ego_mask)
        scene_region = camera.cam.node().getDisplayRegion(0)
        ego_region = scene_region.getWindow().makeDisplayRegion()
        ego_region.setSort(scene_region.getSort() + 1)
        ego_region.setClearDepthActive(True)
        ego_region.setClearDepth(1)
        ego_region.setCamera(camera.cam.attachNewNode(ego_camera))
        ego_region.setActive(True)
        if hybrid:
            matte, tag = matte_pass(engine, camera, ego, ego_mask, scale)
        instances = {asset: [] for asset in models}
        for model in models.values():
            model.detachNode()

        for i, t in enumerate(requested):
            stem = stems[i]
            for pool in instances.values():
                for node in pool:
                    node.hide()
            counts = dict.fromkeys(models, 0)
            for asset, x, y, yaw, _width, length, _height in poses[t]:
                if asset in VEHICLES:
                    asset = vehicle_size(length)
                index = counts[asset]
                counts[asset] += 1
                pool = instances[asset]
                if index == len(pool):
                    pool.append(models[asset].copyTo(engine.origin))
                    if hybrid:
                        pool[-1].setTag(tag, FOREGROUND)
                node = pool[index]
                node.setPos(-y, x, 0)
                node.setH(math.degrees(yaw))
                node.show()

            with Image.open(road_input / scene / f"{stem}.png") as canvas:
                rgb = np.asarray(canvas.convert("RGB"))
            assert rgb.shape == (H, W, 3)
            # The saved canvas uses fixed RGB sentinels for uncovered ground and sky.
            covered = ((rgb != (76, 78, 80)).any(axis=-1) & (rgb != (174, 194, 202)).any(axis=-1))
            rgba = np.dstack([rgb, covered.astype(np.uint8) * 255])
            tex.setRamImageAs(np.ascontiguousarray(rgba[::-1]).tobytes(), "RGBA")
            if i == 0:
                engine.graphicsEngine.renderFrame()
            image = camera.perceive(to_float=False, new_parent_node=chassis,
                                    position=CHASE_POSITION, hpr=CHASE_HPR)
            rgb = np.ascontiguousarray(image[..., ::-1])
            outputs = {f"{stem}.png": rgb}
            if hybrid:
                samples = np.frombuffer(matte.getRamImageAs("R"), dtype=np.uint8).reshape(H * scale, W * scale)[::-1]
                raw, coverage = resolve_foreground(rgb, samples > 127, scale)
                outputs = {f"{stem}.png": raw, f"{stem}.matte.png": coverage}
            for name, frame in outputs.items():
                path = out / name
                pending = path.with_suffix(".partial")
                Image.fromarray(frame).save(pending, format="PNG")
                pending.replace(path)
            if int(t) % 25 == 0 or preview_tick is not None:
                print(f"MESH {scene} {stem}", flush=True)
        if hybrid and preview_tick is None:
            seal(out, files)
    finally:
        close_engine()


def render_ego(out, wh, scale=2):
    """Beauty + foreground matte of our car alone in the SPLAT chase camera at wh, for realook_composite.py sprites.

    Explicit ground frame (mrv/chase_wh.py): Panda world = (-ego_y, ego_x, ego_z) with the road and the tyre contact
    plane at z = 0 and the ego origin under the chassis node (sim convention). The chassis is raised until the car's
    lowest point touches z = 0, and the lens sits at ego (-7.5, 0, 2.4), i.e. 2.4 m above the road like the
    DrivingForward chase camera (ffgs_chase.py), not 2.4 m above the chassis like the MetaDrive keys. 60 deg HFOV, square
    pixels. Before saving, road and tyre-contact points are projected through the real Panda lens and through the splat
    camera; they must agree to 0.05 px. The car need not reach the bottom edge (2.4 m above the road it ends 30 rows above
    it at 512x288): the matte's largest fully opaque piece must match the ego's tight box projected through the splat
    camera (mrv/chase_wh.py ego_component), else nothing is recorded and the job fails.
    """
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.engine.engine_utils import close_engine, get_engine, initialize_engine
    from metadrive.envs.scenario_env import ScenarioEnv
    from panda3d.core import BitMask32, Camera, Point2, Point3, loadPrcFileData
    from PIL import Image
    from mrv.chase_wh import ego_box_px, ego_component, ego_to_panda, ground_probe_points, k_full, panda_chase_offset, \
        panda_lens_project, splat_project

    loadPrcFileData("", "load-display p3headlessgl")
    width, height = wh
    out.mkdir(parents=True, exist_ok=True)
    stem = f"ego_{width}x{height}"
    (out / f"{stem}.json").unlink(missing_ok=True)  # the record exists only for a render that passed every check
    env = ScenarioEnv(dict(use_render=False, image_observation=True, norm_pixel=False,
                           sensors={"rgb": (RGBCamera, width * scale, height * scale)},
                           vehicle_config=dict(image_source="rgb"), use_mesh_terrain=False, log_level=50))
    initialize_engine(env.config)
    engine = get_engine()
    try:
        camera = engine.get_sensor("rgb")
        vfov = 2 * math.degrees(math.atan(math.tan(math.radians(30)) * height / width))
        camera.lens.setFov(60, vfov)
        camera.lens.setNear(.2)
        chassis = engine.render.attachNewNode("level ego chassis")
        chassis.setZ(CHASSIS_HEIGHT)
        terrain = engine.terrain
        axis = np.arange(terrain._heightmap_size) - terrain._heightmap_size // 2
        flat = np.hypot(axis[:, None], axis[None, :]) <= 100
        terrain.get_drivable_region = lambda _: flat[..., None]
        terrain.get_terrain_semantics = lambda _: bytes(terrain.semantic_tex.getExpectedRamImageSize())
        terrain.reset((0, 0))
        terrain.origin.setZ(terrain.origin.getZ() - .025)
        models, ego = load_models(engine, chassis)
        for model in models.values():
            model.detachNode()
        # Tyre contact plane = road = ego z 0: put the car's lowest point exactly on it.
        contact = ego.getTightBounds(engine.render)[0].z
        if abs(contact) > .05:
            raise ValueError(f"Ego tyres sit {contact:+.3f} m from the road at chassis height {CHASSIS_HEIGHT}")
        chassis_z = CHASSIS_HEIGHT - contact
        chassis.setZ(chassis_z)
        assert abs(ego.getTightBounds(engine.render)[0].z) < 1e-4
        position = panda_chase_offset(chassis_z)
        camera.track(chassis, position, CHASE_HPR)
        ego_mask = BitMask32.bit(20)
        for node in engine.render.getChildren():
            if node != chassis:
                node.hide(ego_mask)
        ego.hide(camera.cam.node().getCameraMask())
        ego_camera = Camera("ego foreground")
        ego_camera.setLens(camera.lens)
        ego_camera.setScene(engine.render)
        ego_camera.setCameraMask(ego_mask)
        scene_region = camera.cam.node().getDisplayRegion(0)
        ego_region = scene_region.getWindow().makeDisplayRegion()
        ego_region.setSort(scene_region.getSort() + 1)
        ego_region.setClearDepthActive(True)
        ego_region.setClearDepth(1)
        ego_region.setCamera(camera.cam.attachNewNode(ego_camera))
        ego_region.setActive(True)
        matte, _ = matte_pass(engine, camera, ego, ego_mask, scale, wh)
        engine.graphicsEngine.renderFrame()
        image = camera.perceive(to_float=False, new_parent_node=chassis, position=position, hpr=CHASE_HPR)

        # Shared ground / tyre-contact points through the actual Panda lens vs the splat camera.
        points = ground_probe_points()
        panda = []
        for point in ego_to_panda(points):
            film = Point2()
            if not camera.lens.project(camera.cam.getRelativePoint(engine.render, Point3(*point)), film):
                raise ValueError(f"Probe point {point} is outside the Panda lens")
            panda.append(((film.x + 1) / 2 * width, (1 - film.y) / 2 * height))
        panda = np.array(panda)
        splat = splat_project(points, wh)
        error = float(np.abs(panda - splat).max())
        model_error = float(np.abs(panda - panda_lens_project(points, wh, chassis_z)).max())
        print(f"EGO_GEOMETRY {width}x{height} chassis_z={chassis_z:.4f} contact={contact:+.4f} "
              f"panda_vs_splat_px={error:.4f} panda_vs_model_px={model_error:.4f}", flush=True)
        if error > .05:
            raise ValueError(f"Panda lens and splat camera disagree by {error:.3f} px")

        rgb = np.ascontiguousarray(image[..., ::-1])
        assert rgb.shape == (height * scale, width * scale, 3), rgb.shape
        samples = np.frombuffer(matte.getRamImageAs("R"), dtype=np.uint8).reshape(height * scale, width * scale)[::-1]
        raw, coverage = resolve_foreground(rgb, samples > 127, scale, wh, require_bottom=False)
        for name, frame in ((f"{stem}.png", raw), (f"{stem}.matte.png", coverage)):
            pending = out / f"{name}.partial"
            Image.fromarray(frame).save(pending, format="PNG")
            pending.replace(out / name)  # saved before the check, so a rejected matte can be inspected
        # Our car's tight box, Panda world -> ego frame (ego x = Panda y, ego y = -Panda x), through the splat camera.
        low, high = ego.getTightBounds(engine.render)
        box_ego = [[low.y, -high.x, low.z], [high.y, -low.x, high.z]]
        box = ego_box_px(*box_ego, wh)
        _, piece = ego_component(coverage[..., 3] == 0, box)  # fully opaque pixels
        print(f"EGO_MATTE {width}x{height} " + " ".join(f"{k}={v}" for k, v in piece.items()), flush=True)
        (out / f"{stem}.json").write_text(json.dumps({
            "wh": [width, height], "hfov_deg": 60.0, "vfov_deg": vfov, "supersample": scale, "K": k_full(wh).tolist(),
            "frame": "Panda world = (-ego_y, ego_x, ego_z); road and tyre contact plane z = 0; ego origin under chassis",
            "chassis_z": chassis_z, "contact_at_chassis_height": contact, "lens_offset_from_chassis": list(position),
            "lens_height_above_road": chassis_z + position[2], "hpr": list(CHASE_HPR),
            "probe_max_error_px": {"panda_vs_splat": error, "panda_vs_numpy_model": model_error},
            "ego_box_ego_frame": box_ego, "ego_box_px": list(box), "ego_matte": piece}, indent=2))
        print(f"EGO_SPRITE_SOURCE {out / stem} foreground_px={int((coverage[..., 3] < 128).sum())}", flush=True)
    finally:
        close_engine()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "render", "self-test", "ego-sprite"])
    parser.add_argument("scene", nargs="?")
    parser.add_argument("--tick", type=int)
    parser.add_argument("--hybrid", action="store_true", help="Export RGB and foreground pixels with editable mask M in alpha")
    parser.add_argument("--train", action="store_true", help="Use native training detections and sealed training road canvases")
    parser.add_argument("--road-input", type=Path)
    parser.add_argument("--wh", default=f"{W}x{H}", help="ego-sprite: render size WxH (e.g. 832x480)")
    parser.add_argument("--out", type=Path, help="ego-sprite: output folder")
    args = parser.parse_args()
    self_test()
    if args.mode == "ego-sprite":
        if not args.out:
            parser.error("ego-sprite needs --out")
        render_ego(args.out, tuple(int(side) for side in args.wh.lower().split("x")))
    if args.mode == "prepare":
        (RUN / "poses").mkdir(parents=True, exist_ok=True)
        prepare(args.scene, training=args.train)
    elif args.mode == "render":
        render(args.scene, args.tick, hybrid=args.hybrid, training=args.train, road_input=args.road_input)
