"""CPU-only estimate of remaining approved GPU work from recorded timings (no new probes)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/post_audit_training/remaining_work_cost_estimate.json"


def _load_json(p: Path) -> dict:
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def main() -> int:
    ledger = _load_json(ROOT / "reports/post_audit_training/gpu_wall_ledger.json")
    a2_ev = _load_json(Path.home() / "marinex_data/_audit_2026-12-02/a2_v3/eval_v3.json")
    scenes_a2 = int(a2_ev.get("n_val_scenes") or 386)
    dur_a2 = next(
        (float(s.get("duration_s") or 0) for s in ledger.get("sessions", []) if "a2" in str(s.get("command", "")).lower()),
        23400.0,
    )
    per_scene_a2 = dur_a2 / max(scenes_a2, 1)

    estimates = {
        "schema_version": "remaining_work_cost_v1",
        "method": "scale_a2_v3_per_scene; no_live_gpu_probe",
        "a2_reference": {"n_scenes": scenes_a2, "wall_s_recorded": dur_a2, "per_scene_s": round(per_scene_a2, 2)},
        "approved_r1_v3_eval_s": round(per_scene_a2 * 386, 1),
        "c0_training_s_note": "NOT YET MEASURED — use campaign profile after budget clearance",
        "c0_full_val_eval_s": round(per_scene_a2 * 386, 1),
        "c1_training_s_note": "NOT YET MEASURED",
        "c1_full_val_eval_s": round(per_scene_a2 * 386, 1),
        "ledger_remaining_total_s": ledger.get("remaining_total_s"),
        "preflight_sublimit_exceeded_ledger_estimate": ledger.get("preflight_budget_exhausted"),
        "codex_verification_file": "reports/post_audit_training/time_budget_verification_2026-12-03.json",
        "deferrals": ["M5_cohort", "full_fine_object_grid"],
    }
    vf = _load_json(ROOT / estimates["codex_verification_file"])
    if vf:
        estimates["codex_present"] = True
        estimates["verified_lower_bound_s"] = vf.get("verified_conservative_lower_bound_seconds")
        estimates["preflight_limit_exceeded_at_lower_bound"] = vf.get("preflight_limit_exceeded_even_at_lower_bound")
        estimates["training_eligible_codex"] = vf.get("training_eligible")
        estimates["exact_campaign_remaining_s"] = vf.get("exact_campaign_remaining_seconds")
        estimates["note"] = "Do not subtract lower bound from 96h to infer verified remaining"
    else:
        estimates["codex_present"] = False
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(estimates, indent=2), encoding="utf-8")
    print(json.dumps({"path": str(OUT), "approved_r1_v3_eval_s": estimates["approved_r1_v3_eval_s"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())