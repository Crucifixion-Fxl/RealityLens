"""Dense synchronized VACE window selection shared by export and training."""

import json

FRAMES = 17


def scene_windows(root, allowed):
    windows = []
    for scene in sorted(allowed):
        scene_root = root / "keys" / scene
        if not (scene_root / "DONE").is_file():
            continue
        ticks = json.loads((scene_root / "ticks.json").read_text())["ticks"]
        length = len(ticks)
        if sorted(map(int, ticks)) != list(range(length)):
            raise ValueError(f"{scene}: noncontiguous tick manifest")
        windows.extend((scene, start) for start in range(5, length - FRAMES + 1, 8))
    return windows
