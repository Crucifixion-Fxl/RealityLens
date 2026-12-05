"""Chase-camera intrinsics at other render sizes (real-look 832x480, council/PLAN-realook-sharpness.md rank 1).

Pure numpy, so the MetaDrive env, the DrivingForward venv and the VACE venv can all import it.

The 512x288 chase camera (mrv/guide.py K_CHASE, uncropped) has a 60 deg horizontal field of view, square pixels and its
principal point at the image centre. 832x480 has a different aspect (1.733 vs 1.778), so one field of view must give.
We keep the horizontal field of view and square pixels (as the MetaDrive key renderer does: lens.setFov(60, vfov from
H / W)), so nothing is stretched and the frame grows by 6 rows top and bottom:

    s  = W / 512                        = 1.625
    fx = fy = s * 256 / tan(30 deg)     = 720.5331 (512x288: 443.4050)
    cx, cy  = W / 2, H / 2              = 416, 240
    HFOV 60.000 deg (unchanged); VFOV 2 atan(240 / fy) = 36.844 deg (512x288: 35.983 deg)

A 512x288 image maps into that 832x480 camera exactly by an isotropic x1.625 resize to 832x468 plus 6 black rows top
and bottom (``letterbox``): u' = s u, v' = s v + 6. The upscaled-control arm and the display-time 512 baseline use
this, so all three comparison arms share one pixel geometry.
"""

import math

import numpy as np

BASE_WH = (512, 288)
BASE_CROP = 32  # scorer crop rows at 512x288 (mrv/guide.py CROP)
HFOV_DEG = 60.0
CONTROL_MODES = ("native", "upscaled512")
# Splat chase camera in the ego frame (x forward, y left, z up; z = 0 is the road / tyre contact plane): mrv/guide.py.
CH_BACK, CH_UP, CH_PITCH_DEG = 7.5, 2.4, 8.0
GEOMETRY_MODE = "fixed_rig_camera_only"  # DrivingForward controls: calibrated_sensor rig only, no ego_pose


def parse_wh(text):
    """'832x480' -> (832, 480). VACE needs both sides divisible by 16 (VAE x8, then 2x2 patches)."""
    try:
        w, h = (int(part) for part in str(text).lower().split("x"))
    except ValueError:
        raise ValueError(f"Expected WxH, got {text!r}") from None
    if w <= 0 or h <= 0 or w % 16 or h % 16:
        raise ValueError(f"{w}x{h}: both sides must be positive multiples of 16")
    return w, h


def wh_tag(wh):
    return f"{wh[0]}x{wh[1]}"


def focal(wh):
    return wh[0] / 2 / math.tan(math.radians(HFOV_DEG / 2))


def k_full(wh):
    """Uncropped chase intrinsics at W x H (square pixels, same horizontal field of view, centred)."""
    f = focal(wh)
    return np.array([[f, 0, wh[0] / 2], [0, f, wh[1] / 2], [0, 0, 1.0]])


def fov_deg(wh):
    f = focal(wh)
    return 2 * math.degrees(math.atan(wh[0] / 2 / f)), 2 * math.degrees(math.atan(wh[1] / 2 / f))


def letterbox(src_wh, dst_wh):
    """(scale, rows of padding on top) mapping a src_wh chase image into the dst_wh chase camera exactly."""
    scale = dst_wh[0] / src_wh[0]
    height = src_wh[1] * scale
    pad = (dst_wh[1] - height) / 2
    if abs(height - round(height)) > 1e-9 or abs(pad - round(pad)) > 1e-9 or pad < 0:
        raise ValueError(f"{wh_tag(src_wh)} does not letterbox into {wh_tag(dst_wh)} on whole pixels")
    return scale, int(round(pad))


def scorer_crop(wh):
    """Rows above the 512x288 scorer crop line in the W x H camera (32 at 512x288, 58 at 832x480)."""
    scale, pad = letterbox(BASE_WH, wh)
    return int(round(BASE_CROP * scale)) + pad


def control_mode_id(mode, render_wh):
    """'native' -> 'native832' / 'native512'; 'upscaled512' stays. Legacy records without one are 'native512'."""
    if mode not in CONTROL_MODES:
        raise ValueError(f"Unknown control mode {mode!r}")
    if mode == "upscaled512" and tuple(render_wh) == BASE_WH:
        raise ValueError("upscaled512 needs a render size other than 512x288")
    return f"native{render_wh[0]}" if mode == "native" else mode


def noise_shape(render_wh, frames=17):
    """Wan latent noise for one window: (1, 16, (frames + 3) // 4, H / 8, W / 8)."""
    return 1, 16, (frames + 3) // 4, render_wh[1] // 8, render_wh[0] // 8


def chase_cam_to_ego():
    """4x4 splat chase camera (OpenCV: x right, y down, z forward) -> ego frame; numpy twin of mrv/guide.py."""
    cp, sp = math.cos(math.radians(CH_PITCH_DEG)), math.sin(math.radians(CH_PITCH_DEG))
    t = np.eye(4)
    t[:3, 0] = [0, -1, 0]
    t[:3, 1] = [-sp, 0, -cp]
    t[:3, 2] = [cp, 0, -sp]
    t[:3, 3] = [-CH_BACK, 0, CH_UP]
    return t


def splat_project(points, wh):
    """Ego points [N, 3] -> uncropped pixels [N, 2] in the W x H splat chase camera (ffgs_chase.py geometry)."""
    camera = (np.asarray(points, float) - chase_cam_to_ego()[:3, 3]) @ chase_cam_to_ego()[:3, :3]
    return (camera @ k_full(wh).T)[:, :2] / camera[:, 2:]


def ego_to_panda(points):
    """Ego (x forward, y left, z up, ground z = 0) -> Panda world (x right, y forward, z up, ground z = 0)."""
    points = np.asarray(points, float)
    return np.stack([-points[:, 1], points[:, 0], points[:, 2]], 1)


def panda_chase_offset(chassis_z):
    """Chase lens position relative to a chassis node standing at (0, 0, chassis_z) over the ego origin.

    The splat camera is CH_UP above the road, so relative to the chassis it is CH_UP - chassis_z up (not CH_UP:
    path3_mesh_control.py's key camera sits CH_UP above the chassis, 0.537 m higher than the splat camera).
    """
    return 0.0, -CH_BACK, CH_UP - chassis_z


def panda_lens_project(points, wh, chassis_z):
    """Numpy model of Panda's HPR (0, -8, 0) camera and a PerspectiveLens setFov(60, vfov(H/W)) -> pixels [N, 2]."""
    world = ego_to_panda(points)
    eye = np.array([0, 0, chassis_z]) + panda_chase_offset(chassis_z)
    p = math.radians(-CH_PITCH_DEG)  # Panda pitch about +x; negative looks down
    right, forward, up = np.array([1, 0, 0]), np.array([0, math.cos(p), math.sin(p)]), np.array([0, -math.sin(p), math.cos(p)])
    rel = world - eye
    x, y, z = rel @ right, rel @ forward, rel @ up
    tan_h = math.tan(math.radians(HFOV_DEG / 2))
    tan_v = tan_h * wh[1] / wh[0]
    film = np.stack([x / y / tan_h, z / y / tan_v], 1)
    return np.stack([(film[:, 0] + 1) / 2 * wh[0], (1 - film[:, 1]) / 2 * wh[1]], 1)


# The ego-only sprite render's matte must hold our car where the camera puts it (path3_mesh_control.py ego-sprite and
# realook_composite.py sprite): at least EGO_MIN_INSIDE of the kept piece within the projected ego box (padded by
# EGO_PAD_FRAC of the width), and the piece's bounding box overlapping the projected box by EGO_MIN_BOX_IOU. A real car
# is rounder than its box: the DefaultVehicle silhouette scores IoU 0.66-0.68 at both sizes.
EGO_MIN_INSIDE, EGO_PAD_FRAC, EGO_MIN_BOX_IOU = .95, .03, .35


def ego_box_px(lo, hi, wh):
    """Pixel bounds (u0, v0, u1, v1) of the ego-frame box [lo, hi] (x forward, y left, z up) in the W x H splat chase
    camera. Continuous pixel coordinates: pixel (row r, column c) spans [c, c + 1] x [r, r + 1]."""
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    depth = (corners - chase_cam_to_ego()[:3, 3]) @ chase_cam_to_ego()[:3, 2]
    if (depth <= 0).any():
        raise ValueError("Ego box reaches behind the chase camera")
    uv = splat_project(corners, wh)
    return tuple(float(v) for v in (*uv.min(0), *uv.max(0)))


def ego_component(opaque, box):
    """Our car in an ego-only render's matte: the largest connected opaque piece, checked against the projected ego box.

    No fixed pixel location is assumed (the car need not reach the bottom edge: at 2.4 m above the road it ends 30 rows
    above it at 512x288). Returns (mask, report); raises ValueError when the matte is empty or the piece is far from
    the box (wrong camera, wrong car or a broken render).
    """
    from scipy import ndimage

    opaque = np.asarray(opaque, bool)
    h, w = opaque.shape
    labels, count = ndimage.label(opaque)
    if not count:
        raise ValueError(f"Ego matte is empty: no opaque pixel in the {w}x{h} ego-only render")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    keep = labels == sizes.argmax()
    rows, cols = np.nonzero(keep)
    bbox = (int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1)
    u0, v0, u1, v1 = box
    pad = EGO_PAD_FRAC * w
    inside = float(((cols + .5 >= u0 - pad) & (cols + .5 <= u1 + pad)
                    & (rows + .5 >= v0 - pad) & (rows + .5 <= v1 + pad)).mean())
    overlap = max(0., min(bbox[2], u1) - max(bbox[0], u0)) * max(0., min(bbox[3], v1) - max(bbox[1], v0))
    union = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) + (u1 - u0) * (v1 - v0) - overlap
    report = {"component_px": int(keep.sum()), "components": int(count), "other_px": int(opaque.sum() - keep.sum()),
              "bbox_px": list(bbox), "projected_box_px": [round(float(v), 2) for v in box],
              "rows_above_bottom": int(h - bbox[3]), "inside_box": round(inside, 4),
              "box_iou": round(float(overlap / union), 4)}
    if inside < EGO_MIN_INSIDE or report["box_iou"] < EGO_MIN_BOX_IOU:
        raise ValueError(f"Ego matte piece is far from the projected ego box ({w}x{h}): {report}")
    return keep, report


def ground_probe_points():
    """Shared check points: tyre-contact / road points (z = 0) around and ahead of the car, plus some above the road."""
    road = [(x, y, 0.0) for x in (-1.5, 0.0, 1.5, 2.7, 5.0, 10.0, 25.0) for y in (-3.5, -0.8, 0.0, 0.8, 3.5)]
    return np.array(road + [(x, y, z) for x in (4.0, 12.0) for y in (-2.0, 2.0) for z in (0.5, 1.5)])


def self_test():
    assert parse_wh("832x480") == (832, 480) and parse_wh("512X288") == (512, 288)
    for bad in ("830x480", "832", "0x480"):
        try:
            parse_wh(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    k512, k832 = k_full(BASE_WH), k_full((832, 480))
    scale, pad = letterbox(BASE_WH, (832, 480))
    assert (scale, pad) == (1.625, 6) and letterbox(BASE_WH, BASE_WH) == (1.0, 0)
    # Any 3D point lands where the letterbox moves its 512 pixel: same camera, finer pixels.
    rng = np.random.default_rng(0)
    points = rng.uniform([-20, -6, 2], [20, 6, 80], (1000, 3))
    uv512 = (points @ k512.T)[:, :2] / points[:, 2:]
    uv832 = (points @ k832.T)[:, :2] / points[:, 2:]
    assert np.abs(uv832 - (uv512 * scale + [0, pad])).max() < 1e-9
    assert abs(k832[0, 0] - k832[1, 1]) < 1e-12  # square pixels: no stretched cars
    hfov, vfov = fov_deg((832, 480))
    assert abs(hfov - 60) < 1e-9 and abs(vfov - 36.844) < 1e-3, vfov
    assert abs(fov_deg(BASE_WH)[1] - 35.983) < 1e-3
    assert scorer_crop(BASE_WH) == 32 and scorer_crop((832, 480)) == 58
    assert control_mode_id("native", (832, 480)) == "native832" and control_mode_id("native", BASE_WH) == "native512"
    assert noise_shape((832, 480)) == (1, 16, 5, 60, 104) and noise_shape(BASE_WH) == (1, 16, 5, 36, 64)
    # The Panda chase lens (as the sprite renderer sets it up) sees the road exactly where the splat camera does.
    for wh in (BASE_WH, (832, 480)):
        for chassis_z in (0.537, 0.5):
            assert np.abs(panda_lens_project(ground_probe_points(), wh, chassis_z)
                          - splat_project(ground_probe_points(), wh)).max() < 1e-9
    assert np.allclose(panda_chase_offset(0.537), (0, -7.5, 1.863))
    # Ego matte piece: found wherever the car is (not only at the bottom edge), largest piece wins, loud failures.
    lo, hi = (-2.258, -.934, 0.), (2.316, .934, 1.192)  # DefaultVehicle tight bounds, ego frame
    for wh in (BASE_WH, (832, 480)):
        box = ego_box_px(lo, hi, wh)
        u0, v0, u1, v1 = box
        v, u = np.mgrid[0:wh[1], 0:wh[0]] + .5
        car = ((u - (u0 + u1) / 2) / ((u1 - u0) * .44)) ** 2 + ((v - (v0 + v1) / 2) / ((v1 - v0) * .40)) ** 2 < 1
        assert not car[-1].any(), "the test car must end above the bottom edge, like the real one"
        stray = np.zeros_like(car)
        stray[5:9, 5:9] = True
        mask, report = ego_component(car | stray, box)
        assert (mask == car).all() and report["components"] == 2 and report["other_px"] == 16, report
        for bad, why in ((np.zeros_like(car), "empty"), (np.roll(car, -wh[0] // 3, 1), "far"),
                         (np.pad(car[:, ::3], ((0, 0), (0, wh[0] - car[:, ::3].shape[1]))), "far")):
            try:
                ego_component(bad, box)
            except ValueError as error:
                assert why in str(error), error
            else:
                raise AssertionError(f"{why} ego matte accepted")
    try:
        from mrv.guide import CROP, K_CHASE, KH, KW
        from mrv.guide import chase_cam_to_ego as guide_chase_cam_to_ego
    except ImportError:  # the MetaDrive env has no pyquaternion; the VACE and DrivingForward venvs run this check
        return
    assert (KW, KH, CROP) == (*BASE_WH, BASE_CROP)
    legacy = K_CHASE.copy()
    legacy[1, 2] += CROP
    assert np.abs(legacy - k512).max() < 1e-9, "512x288 intrinsics differ from mrv/guide.py K_CHASE"
    assert np.abs(guide_chase_cam_to_ego() - chase_cam_to_ego()).max() < 1e-12, "chase pose differs from mrv/guide.py"


if __name__ == "__main__":
    self_test()
    print("chase_wh self-test passed", {wh_tag(wh): (k_full(wh)[0, 0], fov_deg(wh)) for wh in (BASE_WH, (832, 480))})
