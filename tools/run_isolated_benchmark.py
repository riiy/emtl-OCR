"""Run the formal prediction process with private mount/network namespaces."""
from __future__ import annotations
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.isolation import namespace_check, check_isolation, sudo_identity
from benchmark.final_preflight import git_revision


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("--help", "-h"):
        print("Usage: sudo -E python tools/run_isolated_benchmark.py --probe")
        print("       sudo -E python tools/run_isolated_benchmark.py --run --final-preflight PATH --env-root PATH [runner options]")
        return 0
    if os.geteuid() != 0:
        raise RuntimeError("Run via sudo; private namespaces require privileges")
    sudo_identity()
    if args[0] in ("--probe", "--run"):
        # Audit the original tracked files before masking labels. This does
        # not evaluate predictions or pass labels to any engine.
        git_revision()
        labels = ROOT / "datasets/labels.csv"
        if not labels.is_file():
            raise RuntimeError("Missing canonical labels.csv before namespace entry")
        command = ["unshare", "--mount", "--net", "--propagation", "private", "--",
                   sys.executable, str(Path(__file__).resolve()), "--inside", *args]
        os.execvp(command[0], command)
    if len(args) < 2 or args[0] != "--inside" or args[1] not in ("--probe", "--run"):
        raise RuntimeError("Invalid isolation arguments")
    namespace_check()
    subprocess.run(["mount", "--bind", "/dev/null", str(ROOT / "datasets/labels.csv")], check=True)
    evidence = check_isolation(ROOT / "datasets")
    if args[1] == "--probe":
        print(json.dumps({"status": "PASS", **evidence}, indent=2))
        return 0
    if any(x == "--validation-pilot" or x == "--environment-only" or x.startswith("--dataset") for x in args[2:]):
        raise RuntimeError("Isolated entry point is for the fixed formal Test only")
    command = [sys.executable, str(ROOT / "tools/run_benchmark.py"), *args[2:]]
    os.execv(command[0], command)


if __name__ == "__main__":
    raise SystemExit(main())
