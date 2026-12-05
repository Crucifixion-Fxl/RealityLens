"""2x Phase 1 beauty, foreground coverage, and ground shadow ratios."""
import argparse
import math
from pathlib import Path

import numpy as np

from path3_mesh_control import (CHASE_HPR, CHASE_POSITION, CHASSIS_HEIGHT, FOREGROUND,
                               H, W, ground_card, load_models, matte_pass, resolve_foreground)
from path3_s2_integrity import bind, read, seal, sha256, verify_series
from path3_v2_poses import BARRIER_BOUNDS
from path3_v2_shadow import ShadowPass

ROAD = Path("runs/path3_empty_s2/val-sealed/road")
SUFFIXES = ("", ".matte", ".shadow")


def render(scene, run, preview_tick=None, pure_3d=False):
    from direct.actor.Actor import Actor
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.engine.asset_loader import AssetLoader
    from metadrive.engine.core.light import Light
    from metadrive.engine.engine_utils import close_engine, get_engine, initialize_engine
    from metadrive.envs.scenario_env import ScenarioEnv
    from panda3d.core import BitMask32, Camera, Shader, Texture, loadPrcFileData
    from PIL import Image

    scale = 2
    loadPrcFileData("", "load-display p3headlessgl")
    phase1 = Path("runs/v2_phase1")
    poses_path = (phase1 if pure_3d else run) / "poses" / f"{scene}.json"
    frames = read(poses_path)
    if preview_tick is not None:
        frames = {str(preview_tick): frames[str(preview_tick)]}
    stems = [f"t{int(t):04d}" for t in frames]
    if pure_3d:
        from path3_v2_pure import PureRoad

        native = PureRoad(scene, run, poses_path, stems, preview_tick)
        if native.ready:
            return
    else:
        out = run / ("geometry" if preview_tick is not None else "val-sealed/controls") / scene
        out.mkdir(parents=True, exist_ok=True)
        files = [out / f"{stem}{suffix}.png" for stem in stems for suffix in SUFFIXES]
    if preview_tick is None and not pure_3d:
        code = Path(__file__).parent
        bind(out, {
            "renderer": {name: sha256(code / f"{name}.py") for name in (
                "path3_mesh_control", "path3_v2_render", "path3_v2_poses", "path3_v2_shadow")},
            "poses": sha256(poses_path),
            "road": [sha256(ROAD / scene / f"{stem}.png") for stem in stems],
        })
        if (out / "ready.json").is_file():
            verify_series(out, [p.name for p in files])
            return

    env = ScenarioEnv(dict(use_render=False, image_observation=True, norm_pixel=False,
                           sensors={"rgb": (RGBCamera, W * scale, H * scale)}, vehicle_config=dict(image_source="rgb"),
                           use_mesh_terrain=False, log_level=50))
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

        def camera_canvas():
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
            return tex

        if pure_3d:
            native.setup(engine, chassis, CHASE_POSITION)
        else:
            tex = camera_canvas()
        models, ego = load_models(engine, chassis)
        low, high = models["barrier"].getTightBounds()
        np.testing.assert_allclose(tuple(high - low), BARRIER_BOUNDS, atol=.01)
        # Preserve the key-relative bumper over the ground while depth-testing all ego parts.
        if not pure_3d:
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
            matte, tag = matte_pass(engine, camera, ego, ego_mask, scale)
        shadows = ShadowPass(engine, camera, scale, Light.direction_pos, native=pure_3d)
        shadows.caster(ego)
        instances = {asset: [] for asset in models}
        actors = {}
        for model in models.values():
            model.detachNode()

        for (tick, frame), stem in zip(frames.items(), stems, strict=True):
            for pool in instances.values():
                for node in pool:
                    node.hide()
            for node, _ in actors.values():
                node.hide()
            counts = dict.fromkeys(models, 0)
            for asset, x, y, yaw, width, length, height, track_id, phase, _ in frame["poses"]:
                if asset == "pedestrian":
                    if track_id not in actors:
                        node = engine.origin.attachNewNode(f"pedestrian-{track_id}")
                        actor = Actor(AssetLoader.file_path("models", "pedestrian", "scene.gltf"))
                        actor.setTransform(models["pedestrian"].getChild(0).getTransform())
                        actor.reparentTo(node)
                        if not pure_3d:
                            node.setTag(tag, FOREGROUND)
                        actors[track_id] = node, actor
                    node, actor = actors[track_id]
                    count = actor.getNumFrames("Take 001")
                    assert count > 1
                    actor.pose("Take 001", min(int(phase * count), count - 1))
                    actor.update()
                else:
                    index = counts[asset]
                    counts[asset] += 1
                    pool = instances[asset]
                    if index == len(pool):
                        pool.append(models[asset].copyTo(engine.origin))
                        if not pure_3d:
                            pool[-1].setTag(tag, FOREGROUND)
                    node = pool[index]
                node.setPos(-y, x, 0)
                node.setH(math.degrees(yaw))
                if asset == "barrier":
                    node.setScale(*(np.array([width, length, height]) / BARRIER_BOUNDS))
                node.show()
                shadows.caster(node)

            if pure_3d:
                native.render(stem, frame, shadows, engine, camera, chassis, CHASE_POSITION, CHASE_HPR)
                continue

            with Image.open(ROAD / scene / f"{stem}.png") as canvas:
                rgb = np.asarray(canvas.convert("RGB"))
            assert rgb.shape == (H, W, 3)
            covered = ((rgb != (76, 78, 80)).any(axis=-1) & (rgb != (174, 194, 202)).any(axis=-1))
            rgba = np.dstack([rgb, covered.astype(np.uint8) * 255])
            tex.setRamImageAs(np.ascontiguousarray(rgba[::-1]).tobytes(), "RGBA")
            shadows.aim(frame["heading"])
            if stem == stems[0]:
                engine.graphicsEngine.renderFrame()
            image = camera.perceive(to_float=False, new_parent_node=chassis,
                                    position=CHASE_POSITION, hpr=CHASE_HPR)
            rgb = np.ascontiguousarray(image[..., ::-1])
            samples = np.frombuffer(matte.getRamImageAs("R"), dtype=np.uint8).reshape(H * scale, W * scale)[::-1]
            raw, coverage = resolve_foreground(rgb, samples > 127, scale)
            ratio = shadows.resolved_ratio()
            assert np.all(ratio[:32] == 65535), "Shadow receiver must leave the sky unchanged"
            for suffix, pixels in zip(SUFFIXES, (raw, coverage, ratio), strict=True):
                path = out / f"{stem}{suffix}.png"
                pending = path.with_suffix(".partial")
                Image.fromarray(pixels).save(pending, format="PNG")
                pending.replace(path)
            if int(tick) % 25 == 0 or preview_tick is not None:
                print(f"MESH {scene} {stem} shadow pixels={(ratio < 65535).sum()}", flush=True)
        if pure_3d:
            native.finish()
        elif preview_tick is None:
            seal(out, files)
        elif (scene, preview_tick) == ("scene-0274", 35):
            for pool in instances.values():
                for node in pool:
                    node.hide()
            for node, _ in actors.values():
                node.hide()
            for _ in range(2):
                engine.graphicsEngine.renderFrame()
            ego_shadow = shadows.resolved_ratio()
            ego_pixels = np.count_nonzero(ego_shadow < 65535)
            assert ego_pixels > 0 and np.any(ratio < ego_shadow), "Expected ego and detected-object shadows"
            print(f"SHADOW {scene} {stem} ego pixels={ego_pixels}", flush=True)
            Image.fromarray(ego_shadow).save(out / f"{stem}.ego-shadow.png")
    finally:
        close_engine()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("run", type=Path)
    parser.add_argument("--tick", type=int)
    parser.add_argument("--pure-3d", action="store_true")
    args = parser.parse_args()
    render(args.scene, args.run, args.tick, args.pure_3d)
