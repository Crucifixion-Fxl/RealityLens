# Mini Reality View

RealityLens vendors the Mini Reality View modules used by its AV2 frontend, offline reference renderer and training scripts. The original project includes additional experiments and demos. [Upstream project](https://taruntomar122.github.io/mini-reality-view/)

The container adds both this directory and `scripts/` to `PYTHONPATH`. The frontend calls `port_env.prepare()` before loading DrivingForward. Its fallback PyTorch3D rotation helpers live alongside the [DrivingForward dependencies](../../pipeline/frontend_src/external/).

Mini Reality View describes itself as a non-commercial learning project.
