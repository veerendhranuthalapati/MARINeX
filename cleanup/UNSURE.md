# Files retained for review

Each item stays in place until its question is resolved. Knip and Vulture findings alone do not prove a file can be removed.

1. `frontend/dist` — Can the running MARINeX Vite preview be stopped before clearing its build?
2. `frontend/src/components/investigation/InvestigationContextPanel.tsx` — Will the new investigation detail view reuse this unmounted panel and its supporting components?
3. `frontend/src/components/ui/PageShell.tsx` — Is PageHero intended to replace this wrapper, including its action slots?
4. `frontend/src/components/ui/rechartsTheme.ts` — Is the uncommitted chart theme still intended for upcoming charts?
5. `frontend/public/theme/ocean-placeholder.webp` — Does any runtime theme loader construct this placeholder name dynamically?
6. `frontend/src/components/investigation/RadialScore.tsx` — Does a consumer outside the scanned tree still need this compatibility re-export?
7. `frontend/src/components/investigation/DataPipelineFlow.tsx` — Is this locally modified diagram still part of the next investigation view?
8. `frontend/scripts/verify_shell.mjs` — Is this manually invoked Playwright check still used for releases?
9. `frontend/src/components/investigation/InvestigationWorkflow.tsx` — Can the workflow be retired together with InvestigationContextPanel, its importer?
10. `frontend/src/components/ui/ProvenanceLabel.tsx` — Is the label still needed by the unmounted context panel?
11. `frontend/src/utils/geospatial.ts` — Will the context panel keep using slickLngLat?
12. `backend/app/api/v1/ais.py` — Is ingest_ais_csv intentionally re-exported for an external caller?
13. `backend/app/api/v1/incidents.py` — Is ev_count reserved for an upcoming evidence count field?
14. `backend/app/services/detection/production_ml.py` — Is the local _os import needed in an optional inference branch?
15. `backend/app/services/inference/sos_vv_experimental.py` — Is default_checkpoint_path a compatibility export for an external script?
16. `Untitled0.ipynb` — Is this notebook still used for experiments or handoff?
17. `scripts/` — Which investigation scripts may be retired after their generated reports and restart dependencies can be checked?
18. `docs/REAL_S1_OFFICIAL_MODEL_SELECTION.md` — Does the current protected evaluator actually choose the highest qualifying threshold?
19. `docs/ML_V2_PHASE09_RECOVERY_20251109.md` — Should this linked recovery filename retain its 2025 date even though its content records 2026?
