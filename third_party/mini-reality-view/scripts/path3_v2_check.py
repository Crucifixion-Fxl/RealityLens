"""Check barrier heading/scale and stationary/held pedestrian gait."""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from path3_v2_poses import BARRIER_BOUNDS, Detection, barrier_geometry, footprint, pose_frames, suppress_barriers


def check(path):
    image = Image.new("RGB", (672, 225), "#20242b")
    draw = ImageDraw.Draw(image)
    size = (.451, 2.058, 1.045)
    asset_bounds = np.array(BARRIER_BOUNDS)
    local = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * asset_bounds[:2] / 2
    for i, degrees in enumerate((0, 45, 90)):
        angle = math.radians(degrees)
        # Detector corner order has box[3] on the long edge and box[4] on the short edge.
        expected = footprint((0, 0), angle, size)
        yaw, sides = barrier_geometry(expected)
        scaled = local * (np.array([*sides, size[2]]) / asset_bounds)[:2]
        scaled_height = asset_bounds[2] * (size[2] / asset_bounds[2])
        c, s = math.cos(yaw), math.sin(yaw)
        panda = scaled @ np.array([[c, s], [-s, c]])
        actual = panda[:, [1, 0]] * [1, -1]
        np.testing.assert_allclose(actual, expected[[3, 0, 1, 2]], atol=1e-10)
        assert abs(scaled_height - size[2]) < 1e-10

        center = np.array([112 + 224 * i, 105])
        for box, color, width in ((expected, "#f0d66d", 6), (actual, "#42d6bd", 2)):
            points = [tuple(pixel) for pixel in box * [74, -74] + center]
            draw.line(points + points[:1], fill=color, width=width)
        draw.text((center[0] - 12, 190), f"{degrees} deg", fill="white")
    draw.text((16, 209), "Yellow: detector footprint    Teal: scaled MetaDrive barrier bounds", fill="white")
    if path:
        image.save(path)

    def detection(asset, x, yaw, speed, score):
        return Detection(asset, np.array([x, 0.]), yaw, size, np.array([speed, 0.]), score)

    low = detection("barrier", 10., 0., 0., .5)
    high = detection("barrier", 10.1, math.pi, 0., .9)
    crossing = detection("barrier", 10.1, math.pi / 2, 0., .7)
    assert [d.score for d in suppress_barriers([low, high, crossing])] == [.9, .7]
    aligned = dict(pose_frames([(0, [low]), (1, [high])]))
    assert abs(aligned[1][0][3]) < 1e-10
    peds = dict(pose_frames([
        (0, [detection("pedestrian", 10., 0., 0., .8)]),
        (1, [detection("pedestrian", 9., 0., 0., .8)]),
        (2, [detection("pedestrian", 8., 0., .31, .8)]),
        (3, []),
        (4, [detection("pedestrian", 6., 0., 0., .8)]),
    ]))
    assert len({frame[0][7] for frame in peds.values()}) == 1
    phases = [peds[t][0][8] for t in peds]
    assert phases[0] == phases[1] == 0 < phases[2] == phases[3] == phases[4]


def check_shadow():
    from types import SimpleNamespace

    from panda3d.core import Point2, Point3, loadPrcFileData
    from direct.showbase.ShowBase import ShowBase

    from path3_mesh_control import CHASE_HPR, CHASE_POSITION, CHASSIS_HEIGHT, H, W
    from path3_v2_shadow import ShadowPass

    loadPrcFileData("", "window-type offscreen\nwin-size 64 64\naudio-library-name null\ngl-version 3 2")
    app = ShowBase()
    try:
        app.cam.setPos(*CHASE_POSITION)
        app.cam.setZ(app.cam.getZ() + CHASSIS_HEIGHT)
        app.cam.setHpr(*CHASE_HPR)
        app.camLens.setFov(60, 36)
        box = app.loader.loadModel("models/box")
        box.reparentTo(app.render)
        box.setPos(0, 5, 0)
        shadow = ShadowPass(app, SimpleNamespace(cam=app.cam, lens=app.camLens), 2, (-100, 100, 100))
        shadow.caster(box)
        for heading in (0, math.pi / 2):
            shadow.aim(heading)
            for _ in range(3):
                app.graphicsEngine.renderFrame()
            ratio = shadow.resolved_ratio()
            assert (ratio[:32] == 65535).all()
            # Project the top center of the caster along the expected sun ray.
            c, s = math.cos(heading), math.sin(heading)
            point = Point3(.5 + c - s, 5.5 - s - c, 0)
            uv = Point2()
            assert app.camLens.project(app.cam.getRelativePoint(app.render, point), uv)
            u, v = int((uv.x + 1) * W / 2), int((1 - uv.y) * H / 2)
            assert ratio[v, u] < 65535
        box.hide()
        for _ in range(2):
            app.graphicsEngine.renderFrame()
        assert (shadow.resolved_ratio() == 65535).all()
    finally:
        app.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--shadow", action="store_true")
    args = parser.parse_args()
    check(args.overlay)
    if args.shadow:
        check_shadow()
