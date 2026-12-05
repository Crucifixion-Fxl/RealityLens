"""Capture metric optical depth alongside simulator RGB and project it into TPV."""

import numpy as np
from panda3d.core import GraphicsOutput, NodePath, Texture


def attach_depth(camera):
    texture = Texture("rig-optical-depth")
    texture.setFormat(Texture.FDepthComponent)
    texture.setComponentType(Texture.TFloat)
    # If RGB uses a tone-map pass, take depth from the scene pass before it.
    buffer = camera.manager.buffers[0] if getattr(camera, "manager", None) else camera.buffer
    buffer.addRenderTexture(texture, GraphicsOutput.RTMCopyRam, GraphicsOutput.RTPDepth)
    return texture


def metric_depth(texture, lens, shape):
    height, width = shape
    if not texture.hasRamImage():
        raise RuntimeError("RGB scene buffer did not copy its depth attachment")
    if texture.getComponentType() != Texture.TFloat or texture.getNumComponents() != 1:
        raise ValueError(f"Expected scalar float depth, got {texture}")
    z = np.frombuffer(texture.getRamImage(), np.float32).reshape(texture.getYSize(), texture.getXSize())
    z = z[:height, :width][::-1]
    if z.shape != shape or not np.isfinite(z).all() or not ((0 <= z) & (z <= 1)).all():
        raise ValueError("Invalid RGB-buffer depth")
    near, far = lens.getNear(), lens.getFar()
    depth = near * far / (far - z * (far - near))
    return np.where(z < 1, depth, 0).astype(np.float32)


class ChaseBuffer:
    def __init__(self, drone, pose, shape):
        self.height, self.width = shape
        self.node = NodePath("tpv")
        self.node.setPos(*pose["pos"])
        self.node.setHpr(0, pose["pitch"], 0)
        self.projection = np.array(drone.lens.getProjectionMat(), dtype=np.float32)

    def camera_rays(self, intrinsic, position, hpr, shape):
        y, x = np.indices(shape, dtype=np.float32) + 0.5  # raster pixel centres
        rays = np.linalg.solve(intrinsic, np.stack((x, y, np.ones_like(x))).reshape(3, -1)).T
        source = NodePath("rig")
        source.setPos(*position)
        source.setHpr(*hpr)
        # Optical x-right/y-down/z-forward -> Panda x-right/y-forward/z-up.
        directions = np.column_stack((rays[:, 0], rays[:, 2], -rays[:, 1], np.zeros(len(rays))))
        matrix = np.array(source.getMat(self.node), dtype=np.float32) @ self.projection
        return directions.astype(np.float32) @ matrix, matrix[3].copy()

    def project(self, views):
        pixels, depths, colors = [], [], []
        for (rays, offset), rgb, depth in views:
            valid = depth.ravel() > 0
            clip = rays[valid] * depth.ravel()[valid, None] + offset
            w = clip[:, 3]
            front = (w > 0) & (np.abs(clip[:, :3]) <= w[:, None]).all(axis=1)
            clip, w = clip[front], w[front]
            u = np.floor((clip[:, 0] / w + 1) * (self.width / 2)).astype(np.int32)
            v = np.floor((1 - clip[:, 1] / w) * (self.height / 2)).astype(np.int32)
            inside = (u < self.width) & (v < self.height) & (u >= 0) & (v >= 0)
            pixels.append(v[inside] * self.width + u[inside])
            depths.append(w[inside])
            colors.append(rgb.reshape(-1, 3)[valid][front][inside])
        pixels, depths, colors = map(np.concatenate, (pixels, depths, colors))
        closest = np.full(self.width * self.height, np.inf, np.float32)
        np.minimum.at(closest, pixels, depths)
        hit = depths == closest[pixels]
        # Stable tie-break if two source samples quantize to the same depth.
        winner = np.full(len(closest), len(pixels), np.int32)
        np.minimum.at(winner, pixels[hit], np.flatnonzero(hit))
        covered = winner < len(pixels)
        rgba = np.zeros((len(winner), 4), dtype=np.uint8)
        rgba[covered, :3] = colors[winner[covered]]
        rgba[covered, 3] = 255
        return rgba.reshape(self.height, self.width, 4)
