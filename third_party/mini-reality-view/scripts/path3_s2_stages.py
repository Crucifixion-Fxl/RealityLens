"""Gate the Path 3 follow-on using the existing signed evaluations."""
from path3_s2_integrity import read, verified_summary

STEPS = (2000, 4000, 6000, 8000)


def stage_gate(summary, baseline_2k):
    step = summary["step"]
    if step == 2000:
        # The follow-on was approved after the original F1 stop and a passing swap.
        return {"verdict": "continue" if summary["swap"]["passed"] else "stop"}

    macro = summary["macro"]
    report = {"verdict": "stop", "edge_recall": macro["recall"]}
    if step == 4000:
        improved = [
            scene for scene, drive in summary["drives"].items()
            if drive["car_f1"] > baseline_2k["drives"][scene]["car_f1"]
        ]
        report["improved_drives_vs_2k"] = improved
        can_continue = macro["car_f1"] >= .28 and macro["recall"] >= .25 and len(improved) >= 3
    elif step == 6000:
        can_continue = macro["car_f1"] >= .37 and macro["recall"] >= .30 and macro["road_iou"] >= .75
    else:
        assert step == 8000
        can_continue = False
    if (macro["car_f1"] > .460 and summary["drive_wins"] >= 3
            and macro["flips"] <= .211 and macro["road_iou"] >= .794):
        report["verdict"] = "win"
    elif can_continue:
        report["verdict"] = "continue"
    return report


def next_stage(run, scenes):
    baseline_2k = None
    for step in STEPS:
        if not verified_summary(run, step, scenes):
            return step, None
        summary = read(run / "eval" / f"step-{step:05d}" / "summary.json")
        assert summary["step"] == step and summary["seed"] == 0 and summary["signed_placement_ticks"] == 199
        assert set(summary["drives"]) == set(scenes) and len(scenes) == 5
        if step == 2000:
            baseline_2k = summary
        gate = stage_gate(summary, baseline_2k)
        if step > 2000:
            assert summary["stage_gate"] == gate
        if gate["verdict"] != "continue":
            return None, {"step": step, **gate}
