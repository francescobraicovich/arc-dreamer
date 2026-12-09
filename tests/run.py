"""Run every test_* function of the given test files (or all of tests/) without pytest: `python tests/run.py [files]`.

pytest runs the same files on the cluster; this is for environments that lack it.
"""
from __future__ import annotations

import importlib.util
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main(argv):
    files = [Path(a) for a in argv] or sorted(HERE.glob("test_*.py"))
    selected = None
    if files and "::" in str(files[0]):
        path, selected = str(files[0]).split("::")
        files = [Path(path)]
    failures = 0
    for path in files:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in sorted(n for n in dir(module) if n.startswith("test_")):
            if selected and name != selected:
                continue
            start = time.time()
            try:
                getattr(module, name)()
                print(f"PASS {path.name}::{name} ({time.time() - start:.1f}s)", flush=True)
            except Exception:
                failures += 1
                print(f"FAIL {path.name}::{name}\n{traceback.format_exc()}", flush=True)
    print(f"{failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
