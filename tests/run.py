"""Run CPU regressions in separate interpreters with fresh RNGs and argv."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def run(root):
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "2")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH")]))
    for case in sorted((root / "tests").glob("*.py")):
        if case.name != "run.py":
            print(case.name, flush=True)
            subprocess.run([sys.executable, str(case)], cwd=root, env=env, check=True)


def main():
    run(ROOT)
    # The training entry point saves runs next to itself, so isolate its outputs.
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("envs", "config", "point_rl", "utils"):
            shutil.copytree(ROOT / name, root / name, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(ROOT / "drones_train.py", root)
        subprocess.run(
            [
                sys.executable,
                "drones_train.py",
                "--device",
                "cpu",
                "-B",
                "4",
                "--max_iterations",
                "1",
                "-e",
                "ci",
            ],
            cwd=root,
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": "2"},
        )


if __name__ == "__main__":
    main()
