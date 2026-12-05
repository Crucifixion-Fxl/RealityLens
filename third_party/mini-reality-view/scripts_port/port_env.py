"""Make DrivingForward-SF importable under torch 2.x without its training stack (works unchanged in the old venv).

DrivingForward's model package imports, at import time, training dependencies inference never uses:
  * pytorch3d.transforms (axis_angle_to_matrix in VFNet / geometry_util, matrix_to_euler_angles in the training loss).
    pytorch3d needs a CUDA build per torch version; shims/pytorch3d vendors pytorch3d 0.7.2's pure-torch
    rotation_conversions.py verbatim (the old venv's version), used only if the real package is missing.
  * its `dataset` package (nuScenes devkit + dgp + boto3 data loaders, for training): stubbed if it cannot import.
  * lpips / tensorboardX (losses and logging): stubbed only if missing (the modern venv installs both).
  * utils.logger (training visualization): stubbed when matplotlib is missing.
A stub raises if anything calls it. prepare() returns what was replaced, and every run records it.

torch >= 2.6 defaults torch.load to weights_only=True; the DrivingForward weights and this project's timeline files
are trusted local files that torch 1.12 loaded in full, so TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD restores that behaviour.
"""
import importlib
import os
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
SHIMS = HERE / "shims"
REPLACED = {}

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


def _drop(name):
    for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
        del sys.modules[key]


def _unavailable(what):
    def fail(*args, **kwargs):
        raise RuntimeError("{} is not available in the modern front-end venv (inference never uses it)".format(what))
    return fail


def _stub(name, attrs, why):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    module.__port_stub__ = why
    sys.modules[name] = module
    REPLACED[name] = why


def prepare(repo):
    repo = Path(repo)
    for path in reversed([str(repo / sub) for sub in ("", "external/packnet_sfm", "external/dgp")]):
        if path not in sys.path:
            sys.path.insert(0, path)
    try:
        import pytorch3d.transforms  # noqa: F401
    except ImportError:
        _drop("pytorch3d")
        sys.path.append(str(SHIMS))
        importlib.invalidate_caches()
        import pytorch3d.transforms  # noqa: F401
        REPLACED["pytorch3d"] = "vendored pytorch3d 0.7.2 transforms/rotation_conversions.py (scripts_port/shims)"
    try:
        import dataset  # noqa: F401  DrivingForward's training data loader
    except ImportError as error:
        _drop("dataset")
        _stub("dataset", {"construct_dataset": _unavailable("DrivingForward's training dataset")},
              "DrivingForward training data loader stubbed ({})".format(error))
    for name, attr in (("lpips", "LPIPS"), ("tensorboardX", "SummaryWriter")):
        try:
            importlib.import_module(name)
        except ImportError as error:
            _stub(name, {attr: _unavailable(name)}, "training-only import stubbed ({})".format(error))
    if importlib.util.find_spec("matplotlib") is None:
        _stub("utils.logger", {"Logger": _unavailable("DrivingForward's training logger")},
              "DrivingForward training logger stubbed (matplotlib missing)")
    return dict(REPLACED)
