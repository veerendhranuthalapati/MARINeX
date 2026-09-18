"""
Archive + extracted-content verification for REAL_S1_V1.

Reports per-archive md5-vs-Zenodo (for downloaded archives) and a py7zr CRC
test, plus profile summaries of every downloaded image/mask. Output:
artifacts/real_s1/verification_report.json (git-ignored) and a terminal PASS.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.real import storage, verify, manifest_build

OUT = Path("artifacts/real_s1")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    root = storage.data_root()
    report: dict = {"archives": [], "images": [], "masks": []}

    records = json.loads((root / "manifests" / "zenodo" / "zenodo_records.json")
                         .read_text(encoding="utf-8"))
    for rec_id, rec in records.items():
        for f in rec["files"]:
            local = root / "raw" / "sentinel1" / rec_id / f["key"]
            entry = {"file": f["key"], "record": rec_id}
            if local.exists():
                entry["archive_md5"] = verify.verify_archive_md5(local, f["md5"])
                entry["sevenz_test"] = verify.verify_archive_7z_test(local)
            else:
                entry["status"] = "not_downloaded"
            report["archives"].append(entry)

    rows = manifest_build.build_manifest_rows()
    status = {}
    for r in rows:
        status.setdefault(r.validation_status, []).append(r.sample_id)
        if r.downloaded and r.image_abs_path:
            report["images"].append({
                "sample_id": r.sample_id, "class": r.klass,
                "sha256": r.image_sha256, "dims": "%dx%dx%d" % (r.width, r.height, r.channels),
                "dtype": r.dtype, "min": r.val_min, "max": r.val_max, "mean": r.val_mean})
        if r.mask_sha256:
            report["masks"].append({
                "sample_id": r.sample_id, "class": r.klass,
                "sha256": r.mask_sha256, "positive_fraction": r.positive_fraction})

    report["status_summary"] = {k: len(v) for k, v in status.items()}
    (OUT / "verification_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")

    bad = [a for a in report["archives"] if (a.get("archive_md5") or {}).get("match") is False]
    print("ARCHIVE STATUS: %s" % ("FAIL" if bad else "PASS"))
    for a in report["archives"]:
        md5 = a.get("archive_md5") or {}
        print("  %-46s %-16s md5_ok=%s" % (a["file"], a.get("status", "downloaded"),
                                            md5.get("match", "n/a")))
    print("downloaded images profiled : %d" % len(report["images"]))
    print("downloaded masks profiled  : %d" % len(report["masks"]))
    print("status summary: %s" % report["status_summary"])
    print("report -> %s" % (OUT / "verification_report.json"))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())