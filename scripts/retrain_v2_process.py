"""Small process-management CLI; no torch import or GPU work."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.training.retrain_runtime import JobLock, detached


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["spawn", "claim"])
    p.add_argument("--spec")
    p.add_argument("--path")
    p.add_argument("--pid", type=int)
    p.add_argument("--job")
    a = p.parse_args()
    if a.action == "claim":
        JobLock(a.path, a.job, a.pid).acquire()
    else:
        spec = json.loads(Path(a.spec).read_text(encoding="utf-8-sig"))
        proc = detached(spec["command"], spec["log"], cwd=str(ROOT))
        Path(spec["pid_file"]).write_text(str(proc.pid))
        print(json.dumps({"pid": proc.pid, "command": spec["command"]}), flush=True)


if __name__ == "__main__":
    main()
