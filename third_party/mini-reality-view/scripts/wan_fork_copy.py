"""The pre-restart copy check of the deterministic replay / resume control (guard F4b): ONE implementation that the slurm script
calls before every restart AND the off-ledger rehearsal calls on purpose with a wrong hash, so the rehearsal exercises the real
check. NEW file.
  copy <src> -> <dst> (byte copy), then sha256(dst) must equal --want (the sha recorded for the step-8 file right after it was
  written). Exit 0 = copy verified; 6 = the copy differs (label "<name> copy differs from <src>"; slurm stops, exit 6);
  3 = could not run (src missing / unreadable, dst not writable): INVALID (tooling).
  python scripts/wan_fork_copy.py --src runs/wan_ctest_detS_<job>/ckpt_8.pt --want <sha> --dst runs/wan_ctest_detD1_<job>/ckpt.pt --name D1
"""
import argparse, hashlib, os, shutil, sys

EXIT_OK, EXIT_DIFFERS, EXIT_COULD_NOT_RUN = 0, 6, 3


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True); p.add_argument("--dst", required=True)
    p.add_argument("--want", required=True, help="sha256 recorded for --src when it was written")
    p.add_argument("--name", default="fork")
    a = p.parse_args(argv)
    try:
        if not os.path.isfile(a.src) or os.path.getsize(a.src) == 0:
            raise FileNotFoundError(f"{a.src} missing or empty at the moment of use")
        os.makedirs(os.path.dirname(a.dst) or ".", exist_ok=True)
        shutil.copyfile(a.src, a.dst)
        got = sha(a.dst)
    except Exception as e:  # noqa: BLE001
        print(f"FORK_COPY INVALID (tooling): {a.name} copy could not run: {type(e).__name__}: {e}", flush=True)
        return EXIT_COULD_NOT_RUN
    if got != a.want:
        print(f"FORK_COPY {a.name} copy differs from {a.src} (sha {got} != {a.want}): exit 6", flush=True)
        return EXIT_DIFFERS
    print(f"FORK_COPY {a.name} ok {got} {a.dst}", flush=True)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
