# SIH26143 API reference (selected)

Base: `/api/v1`

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/incidents` | Create incident |
| GET | `/incidents/{id}` | Detail + slicks + evidence |
| POST | `/incidents/{id}/detect` | Run detector (`method=MOCK` demo) |
| POST | `/drift/{slick_id}/simulate` | Hindcast/forecast |
| POST | `/attribution/{slick_id}/run` | Rank candidates |
| GET | `/incidents/{id}/report` | Investigation report |
| POST | `/pipeline/incidents/{id}/slicks/{sid}/run` | Orchestrated post-detection chain |
| POST | `/demo/seed` | Seed SIH demo data |
| POST | `/demo/cases/{case_id}` | Run scripted case (`incident_complete`) |
| GET | `/pipeline/health` | Pipeline module health |

Authentication follows existing `app/core/config.py` conventions (dev mode may be open).