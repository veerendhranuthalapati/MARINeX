"""Bind a completed ML test run to the exact source used at launch."""
import hashlib
from pathlib import Path


def source_hashes(repo: Path) -> dict:
    paths = set((repo / "ml").rglob("*.py"))
    paths.update((repo / "scripts").glob("*.py"))
    paths.update((repo / "configs").rglob("*.yaml"))
    return {str(p.relative_to(repo)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}
