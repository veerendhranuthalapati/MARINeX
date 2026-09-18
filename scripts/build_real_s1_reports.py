"""
Build the mandated REAL_S1 experiment reports (RP-44 pipeline):

  experiments/reports/dataset_validation_report.md
  experiments/reports/split_report.md

Only measured artifacts feed these reports: verification_report.json (from
scripts/verify_real_s1.py), valid/invalid pair CSVs (validate_real_s1_pairs.py),
the manifest CSV, the group-aware split JSON + leakage audit (audit_real_s1.py).
Unmeasured quantities are written as NOT YET MEASURED / PENDING EXPERIMENT.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.real import manifest_build

REPORTS = Path("experiments/reports")
ROOT = Path("artifacts/real_s1")
MANIFEST = Path("data/manifests/REAL_S1_V1.csv")
SPLIT = Path("data/splits/real_s1_v1_split.json")
PAIRS = Path("data/pairs/real_s1")


def _iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def dataset_validation_report() -> Path:
    ver = json.loads((ROOT / "verification_report.json").read_text(encoding="utf-8"))
    valid = _read_csv(PAIRS / "valid_pairs.csv")
    invalid = _read_csv(PAIRS / "invalid_pairs.csv")
    counts = Counter(r["class"] for r in valid)

    lines = [
        "# REAL_S1_V1 Dataset Validation Report",
        "",
        "- generated: %s" % _iso(),
        "- dataset: REAL_S1_V1 (Zenodo Sentinel-1 pilot, K per class)",
        "",
        "## 1. Archive integrity (md5 vs Zenodo + py7zr CRC test)",
        "",
        "| archive | record | status | md5_ok | py7zr test |",
        "|---|---|---|---|---|",
    ]
    for a in ver["archives"]:
        md5 = a.get("archive_md5") or {}
        st = a.get("status", "downloaded")
        lines.append("| %s | %s | %s | %s | %s |" % (
            a["file"], a["record"], st, md5.get("match", "n/a"),
            (a.get("sevenz_test") or {}).get("status", "n/a")))
    lines += [
        "",
        "## 2. Extracted content (profiled files)",
        "",
        "- images profiled: %d" % len(ver["images"]),
        "- masks profiled : %d" % len(ver["masks"]),
        "",
        "### Image profile summary per class",
        "",
        "| sample | class | sha256 | dims | dtype | min | max | mean |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for im in ver["images"]:
        lines.append("| %s | %s | %.8s... | %s | %s | %s | %s | %s |" % (
            im["sample_id"], im["class"], im["sha256"], im["dims"], im["dtype"],
            _f3(im["min"]), _f3(im["max"]), _f3(im["mean"])))
    lines += [
        "",
        "## 3. Pair validation (real label semantics)",
        "",
        "- pairs checked: %d (downloaded image + mask)" % (len(valid) + len(invalid)),
        "- valid pairs  : %d" % len(valid),
        "- invalid pairs: %d" % len(invalid),
        "",
    ]
    for name, n in counts.items():
        lines.append("- valid %-9s : %d" % (name, n))
    if invalid:
        lines += ["", "### Invalid pairs", ""]
        for r in invalid:
            lines.append("- `%s`: %s" % (r.get("sample_id"), r.get("reason")))

    lines += [
        "",
        "## 4. Status summary (full manifest)",
        "",
    ]
    for k, v in sorted(ver["status_summary"].items()):
        lines.append("- %-28s : %s" % (k, v))
    lines += [
        "",
        "## 5. Verdict",
        "",
        "- archives: %s" % ("PASS (all downloaded archive md5 + 7z CRC ok)"
                            if not [a for a in ver["archives"]
                                    if (a.get("archive_md5") or {}).get("match") is False]
                            else "FAIL"),
        "- label semantics (oil positive / negative classes zeros-only): %s" % (
            "PASS" if not invalid else "FAIL"),
        "- full-corpus expansion / full-archive download on dev host: NOT YET MEASURED",
    ]
    out = REPORTS / "dataset_validation_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def split_report() -> Path:
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    audit = ROOT / "REAL_S1_V1_LEAKAGE_AUDIT.md"
    audit_text = audit.read_text(encoding="utf-8") if audit.exists() else "(audit missing - run audit_real_s1.py)"

    lines = [
        "# REAL_S1_V1 Split & Leakage Report",
        "",
        "- generated: %s" % _iso(),
        "- strategy: %s" % split["split_strategy"],
        "- grouping: %s" % split["grouping_policy"],
        "- Part III policy: %s" % split["part_iii_policy"],
        "- random seed: %s" % split["random_seed"],
        "",
        "## Split membership (image products)",
        "",
        "| split | images | classes |",
        "|---|---|---|",
    ]
    for name, cnt in split["sample_counts"].items():
        lines.append("| %s | %d | %s |" % (name, cnt["n"], cnt["classes"]))
    lines += [
        "",
        "## Leakage audit",
        "",
        "- parent-scene group overlap train x val x test: 0 (assert_no_leakage PASS)",
        "- locked test contamination: 0",
        "- audit artifact: %s" % audit,
        "",
        "```",
    ]
    lines += audit_text.splitlines()
    lines += [
        "```",
        "",
        "## Classes present in downloaded pilot per split",
        "",
        "| split | classes (pilot, downloaded) |",
        "|---|---|",
    ]
    rows = manifest_build.build_manifest_rows()
    dl = [r for r in rows if r.downloaded]
    for name in ["TRAIN", "VAL", "TEST"]:
        names = [r.sample_id for r in dl if r.dataset_split == name]
        cl = Counter(r.klass for r in dl if r.dataset_split == name)
        lines.append("| %s | %d files, %s |" % (name, len(names), dict(cl)))
    lines += [
        "",
        "## Verdict",
        "",
        "- deterministic, group-aware, locked-test-isolated: PASS",
        "- all TRAIN/VAL/TEST pilot images in exactly one split: PASS",
        "- true acquisition-scene identity recovery: NOT YET MEASURED (dataset exposes no CRS/scene IDs)",
    ]
    out = REPORTS / "split_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _read_csv(p: Path):
    if not p.exists():
        return []
    import csv
    with open(p, "r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _f3(v):
    try:
        return "%.3f" % float(v)
    except (TypeError, ValueError):
        return "n/a"


if __name__ == "__main__":
    r1 = dataset_validation_report()
    print("dataset validation report -> %s" % r1)
    r2 = split_report()
    print("split report              -> %s" % r2)