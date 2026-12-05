"""Count and summarize Path 3 evaluation results without loading any models."""
import json
import os


def write_json(path, value):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def ratios(tp, fp, fn):
    return {
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    }


def aggregate(rows):
    total = {key: sum(row[key] for row in rows)
             for key in ("tp", "fp", "fn", "intersection", "union", "near_tp", "near_gt", "matched_iou_sum")}
    return {**ratios(total["tp"], total["fp"], total["fn"]), "ticks": len(rows),
            "hull_iou": total["intersection"] / total["union"] if total["union"] else None,
            "matched_instance_iou": total["matched_iou_sum"] / total["tp"] if total["tp"] else None,
            "near_car_recall": total["near_tp"] / total["near_gt"] if total["near_gt"] else None,
            **total}


def phases(rows):
    return {**{str(p): aggregate([r for r in rows if r["tick"] % 5 == p]) for p in range(5)},
            "all": aggregate(rows), "intermediate": aggregate([r for r in rows if r["tick"] % 5])}
