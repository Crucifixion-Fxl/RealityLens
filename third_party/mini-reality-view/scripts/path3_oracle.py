"""Score grounded nuScenes oracle hulls against cached Path 3 game-key masks."""
import argparse
import json
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes

from mrv.carmap import W, gt_frame
from path3_judge import pair_masks, predict_masks
from path3_metrics import ratios, write_json


def oracle(root):
    rows = json.loads((root / "stage1_manifest.json").read_text())
    nusc = NuScenes("v1.0-trainval", "data/nuscenes_full", verbose=False)
    result = {}
    for scene, timeline in rows.items():
        tp = fp = fn = 0
        for row in timeline:
            if row["token"] is None:
                continue
            prediction = predict_masks(gt_frame(nusc, row["token"]), .3)
            with np.load(root / "key_masks" / scene / f"t{row['tick']:04d}.npz") as data:
                keys = np.unpackbits(data["cars"], axis=-1, count=W).astype(bool)
            matched = len(pair_masks(prediction, keys))
            tp += matched
            fp += len(prediction) - matched
            fn += len(keys) - matched
        result[scene] = ratios(tp, fp, fn)
    write_json(root / "keyframe-oracle.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    oracle(parser.parse_args().root)
