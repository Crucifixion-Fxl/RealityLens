"""Fill the mixed fit's per-window latent cache in parallel, then exit (no training).

Runs train_vace_sim.py main() with the exact same arguments as the fit, so the cache folder id is identical, but each
helper only encodes windows[SHARD::NSHARDS]. The fit reuses any cache file that already exists (atomic saves), so
helpers and the fit can run at the same time.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_vace_sim as t  # noqa: E402

SHARD, NSHARDS = int(os.environ["SHARD"]), int(os.environ["NSHARDS"])
original = t.encode_training


def sliced(args, windows, identity, vae, dtype, device, sim_targets=None):
    out = original(args, windows[SHARD::NSHARDS], identity, vae, dtype, device, sim_targets=sim_targets)
    if sim_targets is not None or not args.real_train:
        print(f"HELPER_DONE shard {SHARD}/{NSHARDS}", flush=True)
        sys.exit(0)
    return out


t.encode_training = sliced
sys.argv[0] = t.__file__
t.main()
