"""Finish p2 report after stage C (D, figures, verdict)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.blob_shortcut_diagnosis_p2 as p2

pj = p2._paths()["json"]
state = json.loads(pj.read_text(encoding="utf-8"))
scenes, blobs = p2.load_data()
budget = 3600
p2.stage_d(state, scenes, budget)
p2.make_figures(state, scenes)
p2.verdict_p2(state)
pj.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
p2._paths()["report"].write_text(p2.render_report(state), encoding="utf-8")
print("finished", state.get("verdict_p2", {}).get("overall"))