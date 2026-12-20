import sqlite3

from app.core.sqlite_compat import backup_sqlite, migrate, pending_columns


def test_additive_migration_preserves_rows_and_backup(tmp_path):
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE vessels (id TEXT PRIMARY KEY, vessel_name TEXT)")
        db.execute("INSERT INTO vessels VALUES ('v1', 'Fixture Vessel')")
        db.commit()
    backup = tmp_path / "legacy_backup.db"
    backup_sqlite(path, backup)
    with sqlite3.connect(path) as db:
        assert pending_columns(db)
        assert migrate(db)
        assert pending_columns(db) == []
        assert migrate(db) == []
        assert db.execute("SELECT id, vessel_name, callsign FROM vessels").fetchone() == ('v1', 'Fixture Vessel', None)
    with sqlite3.connect(backup) as db:
        assert db.execute("SELECT id, vessel_name FROM vessels").fetchone() == ('v1', 'Fixture Vessel')
        assert 'callsign' not in {row[1] for row in db.execute("PRAGMA table_info(vessels)")}
