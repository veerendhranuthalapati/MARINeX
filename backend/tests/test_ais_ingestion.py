from pathlib import Path

from app.services.ais.ingestion import ingest_ais_csv


def test_ingest_valid_fixture():
    path = Path(__file__).resolve().parents[1] / "fixtures" / "sih26143" / "synthetic_vessels_abc.csv"
    report = ingest_ais_csv(path, source_name="synthetic_abc_test")
    assert report.total_rows == 7
    assert report.accepted == 7
    assert report.rejected == 0


def test_ingest_rejects_bad_mmsi(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text(
        "mmsi,timestamp,latitude,longitude,speed_knots\n"
        "123,2026-03-01T05:00:00Z,19.35,71.42,10\n",
        encoding="utf-8",
    )
    report = ingest_ais_csv(bad, source_name="bad")
    assert report.invalid_mmsi >= 1
    assert report.accepted == 0