"""Prefetch only the camera frames needed by each control plane, in emission order."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import islice

import numpy as np
import torch

from realitylens.temporal import chunk_ticks, num_chunks, source_ticks


@dataclass
class ControlPlane:
    sources: list[int]
    unique_sources: list[int]

    def stack(self, rendered):
        rgb = torch.stack([rendered[t][0] for t in self.sources])
        coverage = torch.stack([rendered[t][1] for t in self.sources])
        return rgb, coverage


class CameraControls:
    def __init__(self, frontend, loader, schedule, wh, mode, capture):
        self.frontend = frontend
        self.loader = loader
        self.schedule = schedule
        self.planes = []
        count = len(schedule)
        for k in range(num_chunks(count)):
            sources = source_ticks(k, count, mode)
            self.planes.append(ControlPlane(sources, list(dict.fromkeys(sources))))

        width, height = wh
        self.rgb = np.zeros((count, height, width, 3), np.uint8) if capture else None
        self.coverage = np.zeros((count, height, width), bool) if capture else None

    def prefetch(self, depth):
        """Prime the queue before timing starts, then replace each consumed frame."""
        handles = (
            self.loader.submit(self.schedule[t][3])
            for plane in self.planes
            for t in plane.unique_sources
        )
        pending = deque(islice(handles, depth))

        def frames():
            while pending:
                cameras = self.loader.get(pending.popleft())
                next_handle = next(handles, None)
                if next_handle is not None:
                    pending.append(next_handle)
                yield cameras

        return frames()

    def render(self, plane, camera_frames):
        rendered = {}
        for t in plane.unique_sources:
            result = self.frontend.render_chase_gpu(next(camera_frames), composite_ego=True)
            rgb, coverage = result["rgb_u8"], result["keep"]
            rendered[t] = rgb, coverage
            if self.rgb is not None:
                self.rgb[t] = rgb.cpu().numpy()
                self.coverage[t] = coverage.cpu().numpy()
        return rendered

    def expand_held_frames(self):
        """Materialize repeated control frames for the CausVid sequence verifier."""
        for k, plane in enumerate(self.planes):
            for dst, src in zip(chunk_ticks(k), plane.sources):
                if dst < len(self.schedule):
                    self.rgb[dst] = self.rgb[src]
                    self.coverage[dst] = self.coverage[src]
