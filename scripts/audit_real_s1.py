"""
Automated leakage audit for REAL_S1_V1 (mandated artifact name).

Re-validates group-level separation + locked-test isolation, reruns pair
validation, checks exact-content (sha256) duplicates across splits, and writes
artifacts/real_s1/REAL_S1_V1_LEAKAGE_AUDIT.md. Exits non-zero on leakage.
"""

from __future__ import annotations
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.real import manifest_build, scene, validate, inspect

OUT = Path("artifacts/real_s1")
AUDIT = OUT / "REAL_S1_V1_LEAKAGE_AUDIT.md"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = manifest_build.build_manifest_rows()
    split = scene.group_aware_split(rows, seed=42)
    scene.assert_no_leakage(split)

    results = validate.validate_downloaded(rows)
    invalid = [r for r in results if not r.valid]
    summary = inspect.build_summary(rows)

    # exact-content collision check across the splits that have downloaded data
    downloaded = {r.sample_id: r for r in rows if r.downloaded}
    downloaded = sorted(downloaded.values(), key=lambda r: r.sample_id)
    by_hash = {}
    for r in downloaded:
        by_hash.setdefault(r.image_sha256, []).append(r.sample_id)
    content_dups = [ids for ids in by_hash.values() if len(ids) > 1]

    md_lines = [
        "# REAL_S1_V1 LEAKAGE AUDIT",
        "",
        "- generated: %s" % datetime.now(timezone.utc).isoformat(),
        "- split strategy: %s" % split["split_strategy"],
        "- grouping: %s" % split["grouping_policy"],
        "- locked test: %s" % split["part_iii_policy"],
        "",
        "## Split membership",
        "",
        "| split | samples | classes |",
        "|---|---|---|",
    ]
    for name, cnt in split["sample_counts"].items():
        md_lines.append("| %s | %d | %s |" % (name, cnt["n"], cnt["classes"]))
    md_lines += [
        "",
        "## Group overlap (parent_scene_id)",
        "",
        "- train x val : %s" % _or_none(split["parent_scenes"], "train", "val"),
        "- train x test: %s" % _or_none(split["parent_scenes"], "train", "test"),
        "- val  x test : %s" % _or_none(split["parent_scenes"], "val", "test"),
        "- locked vs train/val/test contamination: %s" % len(
            (set(split["parent_scenes"]["train"]) | set(split["parent_scenes"]["val"])
             | set(split["parent_scenes"]["test"])) & set(split["parent_scenes"]["locked_test"])),
        "",
        "## Pair validation",
        "",
        "- pairs checked: %d" % len(results),
        "- invalid pairs: %d" % len(invalid),
    ]
    for r in invalid:
        md_lines.append("  - `%s`: %s" % (r.sample_id, r.reason))
    md_lines += [
        "",
        "## Content duplicates (sha256, downloaded pilot)",
        "",
        "- duplicate groups: %d" % len(content_dups),
        "  %s" % ("; ".join(str(g) for g in content_dups) if content_dups else "(none)"),
        "",
        "## Verification status",
        "",
    ]
    for k, v in summary["validation_status"].items():
        md_lines.append("- %s: %s" % (k, v))

    verdict = "PASS" if not invalid and not content_dups else "FAIL"
    md_lines.insert(1, "\n**VERDICT: %s**" % verdict)

    AUDIT.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("AUDIT      : %s" % verdict)
    print("invalid    : %d pairs" % len(invalid))
    print("content dup: %d groups" % len(content_dups))
    print("report     : %s" % AUDIT)
    return 0 if verdict == "PASS" else 1


def _or_none(groups, *keys, key2=None):
    intr = set(groups[keys[0]])
    for k in keys[1:]:
        intr &= set(groups[k])
    if key2:
        intr &= set(groups[key2])
    return len(intr) if intr else 0


if __name__ == "__main__":
    raise SystemExit(main())