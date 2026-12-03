"""Convert every export of the toy database and compare it with the original SQLite file:
same tables, same rows (numbers compared as numbers), same foreign keys."""

import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from abiss_gateway.convert import convert_upload  # noqa: E402

TOY = Path.home() / "abiss-live" / "toy_db"
DB = sys.argv[1] if len(sys.argv) > 1 else "bikeshare_toy"
ORIGINAL = TOY / DB / f"{DB}.sqlite"


def snapshot(db: Path):
    con = sqlite3.connect(db)
    names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    data, fks = {}, {}
    for t in names:
        rows = con.execute(f'SELECT * FROM "{t}" ORDER BY 1').fetchall()
        data[t] = [tuple(float(v) if isinstance(v, (int, float)) else v for v in r) for r in rows]
        fks[t] = {(r[3], r[2], r[4]) for r in con.execute(f'PRAGMA foreign_key_list("{t}")')}
    con.close()
    return names, data, fks


expected = snapshot(ORIGINAL)
ok = True
for export in sorted(p for p in (TOY / "exports").iterdir() if p.name.startswith(DB)):
    with tempfile.TemporaryDirectory() as tmp:
        report = convert_upload(export, Path(tmp), DB)
        names, data, fks = snapshot(report.db_path)
        checks = {
            "tabelle": names == expected[0],
            "righe": data == expected[1],
            "chiavi esterne": fks == expected[2],
            "descrizioni": (report.db_path.parent / "database_description").is_dir() if export.name == f"{DB}.zip" else True,
        }
        inferred = sum(k.kind == "foreign" for k in report.inferred_keys)
        print(f"{export.name:28} formato={report.source_format:6} " + " ".join(f"{k}={'OK' if v else 'NO'}" for k, v in checks.items()) + f" fk_dedotte={inferred} avvisi={len(report.warnings)}")
        if not all(checks.values()):
            ok = False
            for t in expected[0]:
                if fks.get(t) != expected[2].get(t):
                    print("   fk", t, "attese", expected[2].get(t), "ottenute", fks.get(t))
                if data.get(t) != expected[1].get(t):
                    print("   dati diversi in", t)
sys.exit(0 if ok else 1)
