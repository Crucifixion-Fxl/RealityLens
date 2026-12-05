"""Backward-compatibility shim delegating to `scripts/run_realtime.py`."""
import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[2]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from scripts.run_realtime import main

if __name__ == "__main__":
    main()
