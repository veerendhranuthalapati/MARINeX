# DISABLED — unauthorized a2-only auto-launch removed per 04_fix_eval_thermal_and_guarded_launch.txt
# Use scripts/post_audit_campaign_controller.py after ALL preflight gates pass.
$ErrorActionPreference = "Stop"
Write-Error @"
This watcher is disabled. It previously launched C0 when only a2_gate passed.
Required: full G01-G12 preflight evidence and post_audit_campaign guarded launch.
See reports/agent_prompts_2026-12-02/04_fix_eval_thermal_and_guarded_launch.txt
"@
exit 1