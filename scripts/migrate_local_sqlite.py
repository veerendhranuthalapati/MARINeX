"""Inspect or apply the additive compatibility migration to an explicit SQLite file."""
from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.core.sqlite_compat import backup_sqlite, migrate, pending_columns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--apply", action="store_true", help="Back up the database and add missing nullable columns")
    args = parser.parse_args()
    path = args.database.resolve()
    if not path.is_file():
        parser.error("database must be an existing SQLite file")
    with sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True) as check:
        missing = pending_columns(check)
    print(f"Missing compatible columns: {len(missing)}")
    for table, column, _ in missing:
        print(f"  {table}.{column}")
    if args.apply and missing:
        backup = path.with_name(f"{path.stem}.before_marinex_compat_{datetime.now().strftime('%Y%m%d_%H%M%S')}{path.suffix}")
        backup_sqlite(path, backup)
        with sqlite3.connect(str(path)) as connection:
            added = migrate(connection)
        print(f"Backup: {backup}")
        print(f"Added {len(added)} nullable columns.")


if __name__ == "__main__":
    main()
