"""
Unified entry point for REAL_S1_V1 dataset setup (inventory, development acquire, verify).

Does not start model training. Part III is archive-only via --locked-archive-only.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.real import dataset_setup as ds, storage, zenodo
from ml.data.real.dataset_setup import (
    MANIFEST_CSV,
    SPLIT_JSON,
    build_inventory_outputs,
    duplicate_audit_development,
    manifest_member_mapping_check,
    quarantine_locked_test_caches,
    verify_development_npz,
    verify_mask_archives,
    verify_split_counts,
    write_setup_report,
)
_PY = sys.executable


def _prepare():
    from scripts import prepare_real_s1_full as mod
    return mod


def _fetch():
    from scripts import fetch_real_s1 as mod
    return mod


def _fetch_metadata(list_only: bool = True, force: bool = False) -> int:
    meta = storage.data_root() / "manifests" / "zenodo" / "zenodo_records.json"
    if not force and meta.exists():
        return 0
    ns = argparse.Namespace(list_only=list_only, k=1, skip_masks=True, skip_images=True)
    if not list_only:
        ns = argparse.Namespace(list_only=False, k=1, skip_masks=False, skip_images=True)
    return _fetch().run(ns)


def _mask_acquisition() -> int:
    ns = argparse.Namespace(list_only=False, k=1, skip_masks=False, skip_images=True)
    return _fetch().run(ns)


def _development_jobs(only_missing: bool = True) -> int:
    """Run Part I/II archive jobs sequentially (never Part III extraction)."""
    pr = _prepare()
    manifest = pr.load_manifest()
    index = pr.read_index()
    rc = 0
    for job_id, rec_id, klass in pr.DEVELOPMENT_JOBS:
        if klass is None:
            sels = manifest[manifest["source_record"] == rec_id]
        else:
            sels = manifest[(manifest["source_record"] == rec_id)
                            & (manifest["class"] == klass)]
        todo = [s for s in sels["sample_id"] if pr.needs_cache(s, index)]
        if only_missing and not todo:
            print("skip job %s (all cached)" % job_id)
            continue
        print(">>> development job %s (%d pending)" % (job_id, len(todo)))
        args = argparse.Namespace(
            dry_run=False,
            steps="archives",
            only_job=job_id,
            skip_7z_test=False,
            keep_archives=True,
            fail_fast=True,
            streams=0,
            cache_workers=4,
            refresh_zenodo_meta=False,
            locked_archive_only=False,
        )
        # invoke main body without re-parsing (import side effects: prepare lock)
        st = pr.process_job(
            job_id, rec_id, klass,
            manifest,
            pr.load_split_map(),
            pr.load_zenodo_meta(),
            pr.load_members_by_archive(pr.load_zenodo_meta()),
            index,
            pr.read_state(),
            args,
        )
        index = pr.read_index()
        if st.get("failed"):
            rc = 3
            break
    return rc


def cmd_inventory(_args) -> int:
    storage.ensure_layout()
    summary = build_inventory_outputs()
    print(json.dumps(summary, indent=2))
    return 0


def cmd_dry_run(_args) -> int:
    storage.ensure_layout()
    build_inventory_outputs()
    return subprocess.call(
        [_PY, str(Path(__file__).parent / "prepare_real_s1_full.py"), "--dry-run"])


def cmd_verify(_args) -> int:
    storage.ensure_layout()
    records = zenodo.REAL_S1_RECORDS
    cached = ds.load_zenodo_records_cached()
    if not cached:
        _fetch_metadata(list_only=True)
        cached = ds.load_zenodo_records_cached()
    split_ok, split_issues, split_df = verify_split_counts()
    map_ok, map_issues = manifest_member_mapping_check(cached)
    mask_ok, mask_issues = verify_mask_archives(cached)
    quarantine_locked_test_caches(dry_run=False)
    npz_df = verify_development_npz()
    dup_df = duplicate_audit_development()
    out = ds._reports_setup_dir()
    split_df.to_csv(out / "SPLIT_VERIFICATION.csv", index=False)
    archives_df = __import__("pandas").DataFrame(ds.archive_inventory(cached))
    archives_df.to_csv(out / "ARCHIVE_VERIFICATION.csv", index=False)
    npz_df.to_csv(out / "CACHE_VERIFICATION.csv", index=False)
    npz_df[~npz_df["ok"]].to_csv(out / "FAILED_SAMPLES.csv", index=False)
    dup_df.to_csv(out / "DUPLICATE_AUDIT.csv", index=False)
    index = ds.read_cache_index()
    assign = ds.load_split_assignments()
    dev_idx = [index[s] for s in index if assign.get(s) != "LOCKED_TEST"]
    stats_df = __import__("pandas").DataFrame(dev_idx)
    if not stats_df.empty:
        stats_df.to_csv(out / "DATASET_STATISTICS.csv", index=False)
    npz_df[npz_df["ok"]].to_csv(out / "IMAGE_INTEGRITY.csv", index=False)
    npz_df[npz_df["ok"]][["sample_id", "positive_pixels", "mask_sha256"]].to_csv(
        out / "MASK_INTEGRITY.csv", index=False)
    dev_ok = int(npz_df["ok"].sum())
    dev_total = len(npz_df)
    go = split_ok and map_ok and mask_ok and dev_ok == dev_total
    locked_md = [
        "# LOCKED_HOLDOUT_STATUS",
        "",
        "Part III must remain archive-only for blind holdout evaluation.",
        "",
    ]
    exp_path = storage.data_root() / "manifests" / "locked_test_exposure.json"
    exposure = json.loads(exp_path.read_text(encoding="utf-8")) if exp_path.exists() else {}
    locked_md.append("```json\n%s\n```" % json.dumps(exposure, indent=2))
    (out / "LOCKED_HOLDOUT_STATUS.md").write_text("\n".join(locked_md), encoding="utf-8")
    write_setup_report(go, {
        "split_ok": split_ok,
        "split_issues": split_issues,
        "manifest_mapping_ok": map_ok,
        "manifest_mapping_issues": map_issues[:20],
        "mask_archives_ok": mask_ok,
        "mask_issues": mask_issues,
        "development_npz_verified": "%d/%d" % (dev_ok, dev_total),
        "locked_exposure": exposure,
    })
    print("verify GO=%s development_npz=%d/%d" % (go, dev_ok, dev_total))
    return 0 if go else 2


def cmd_development(args) -> int:
    if not MANIFEST_CSV.exists() or not SPLIT_JSON.exists():
        raise SystemExit("manifest/split missing in repo")
    storage.ensure_layout()
    _fetch_metadata(list_only=True)
    _mask_acquisition()
    quarantine_locked_test_caches(dry_run=False)
    return _development_jobs(only_missing=not args.force)


def cmd_locked_archive_only(args) -> int:
    storage.ensure_layout()
    rc = _fetch_metadata(list_only=True, force=args.refresh_meta)
    if rc != 0:
        return rc
    argv = [
        str(Path(__file__).parent / "prepare_real_s1_full.py"),
        "--locked-archive-only",
    ]
    if args.refresh_meta:
        argv.append("--refresh-zenodo-meta")
    prep = Path(__file__).parent / "prepare_real_s1_full.py"
    return subprocess.call([_PY, str(prep)] + argv[1:])


def cmd_report(_args) -> int:
    return cmd_verify(_args)


def main() -> int:
    ap = argparse.ArgumentParser(description="REAL_S1_V1 dataset setup orchestrator")
    ap.add_argument("--inventory", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--development", action="store_true")
    ap.add_argument("--locked-archive-only", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="alias for --development (resumable jobs)")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--repair-cache", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="re-run development jobs even if caches appear complete")
    ap.add_argument("--refresh-meta", action="store_true")
    args = ap.parse_args()
    n = sum((
        args.inventory, args.dry_run, args.development, args.locked_archive_only,
        args.verify, args.resume, args.report, args.repair_cache,
    ))
    if n != 1:
        ap.error("specify exactly one of --inventory, --dry-run, --development, "
                 "--locked-archive-only, --verify, --resume, --report, --repair-cache")
    if args.repair_cache:
        raise SystemExit("--repair-cache: pass sample IDs via prepare_real_s1_full "
                         "for explicit repairs (no silent mass rebuild)")
    if args.resume:
        args.development = True
    if args.inventory:
        return cmd_inventory(args)
    if args.dry_run:
        return cmd_dry_run(args)
    if args.development:
        return cmd_development(args)
    if args.locked_archive_only:
        return cmd_locked_archive_only(args)
    if args.verify or args.report:
        return cmd_verify(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())