"""Exit 0 once a training run has completed and its process has exited (its last checkpoint is saved)."""
import json
import os
import sys

progress = json.load(open(os.path.join(sys.argv[1], "progress.json")))
if progress.get("status") != "completed":
    sys.exit(1)
try:
    os.kill(int(progress["pid"]), 0)
    sys.exit(1)  # Still saving.
except (ProcessLookupError, KeyError, ValueError):
    sys.exit(0)
