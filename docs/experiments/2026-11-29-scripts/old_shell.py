"""`rl.evaluate` with the shell every reported number was scored with
(skeleton, lungs and soft peaks; the viewer dropped the lungs peak on
2026-11-15, docs/experiments/2026-11-28-sac-v3.md).

    .venv/bin/python docs/experiments/2026-11-29-scripts/old_shell.py CKPT --split val --out X.json [...]
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
import transfer  # noqa: E402

OLD_SHELL = ("skeleton", "lungs", "soft")
transfer.UNLABELLED_PEAKS = OLD_SHELL

import visibility  # noqa: E402
from rl import evaluate  # noqa: E402

if __name__ == "__main__":
    print(f"[old_shell] shell {transfer.UNLABELLED_PEAKS}, visibility on "
          f"{visibility.use_device(os.environ.get('VISIBILITY_DEVICE', 'auto'))}", flush=True)
    evaluate.main(sys.argv[1:])
