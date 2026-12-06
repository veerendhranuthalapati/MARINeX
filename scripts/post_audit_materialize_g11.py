"""Write G11 launch materialization artifact."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/post_audit_training/g11_launch_materialization.json"


def main() -> int:
    sys.path.insert(0, str(ROOT))
    from ml.training.post_audit_g11_materialize import build_g11_materialization

    payload = build_g11_materialization(ROOT)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(OUT)
    print(json.dumps({"path": str(OUT), "only_pos_weight_differs": payload.get("only_pos_weight_differs")}, indent=2))
    return 0 if payload.get("only_pos_weight_differs") else 1


if __name__ == "__main__":
    raise SystemExit(main())