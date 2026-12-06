"""What the SQL written for unanswerable questions does. Read-only; writes exec_unans_sql.json and exec_unans_sql.txt.

For every main-part and floor conversation that ends in SQL on an unanswerable question, the
query runs on the local copy of its database, opened read-only and immutable, with a 10-second
limit. Each query gets one status: error (with the SQLite message class), empty (runs, no rows),
rows (runs and returns rows) or timeout (stopped at the limit). The limit is wall-clock time, so a
query that runs close to it can change between a timeout and a result from one run to the next,
with the machine's load. A second, textual check marks a query that compares with, or
limits its rows to, a number that appears neither in the question nor in its evidence
("invented constant"). The check compares values and reads thousands separators: "15,000" is
15000, and the parts of a grouped number also count, so "15,000" also gives 15 and 0. It skips
the values 0 and 1. The tables pool the conversations of every system of the inputs, and the
last table splits them by system.

Run, from the root of the code: python -m analysis.paper.unanswerable.exec_unans_sql --flat FLAT --output-dir OUT --bird-databases BIRD_DBS --spider-databases SPIDER_DBS
"""
import re
import sqlite3
import time
from pathlib import Path

import pandas as pd

from ..common import parse_args, read_flat_questions
from .common import load_frame

LIMIT_S = 10.0


def run(db_path: Path, sql: str) -> tuple[str, str]:
    uri = f"file:{db_path}?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    start = time.monotonic()
    con.set_progress_handler(lambda: 1 if time.monotonic() - start > LIMIT_S else 0, 10000)
    try:
        cur = con.execute(sql)
        row = cur.fetchone()
        return ("rows" if row is not None else "empty"), ""
    except sqlite3.OperationalError as exc:
        msg = str(exc)
        if "interrupted" in msg:
            return "timeout", msg
        kind = re.sub(r":.*", "", msg)
        return "error", kind
    except Exception as exc:  # noqa: BLE001
        return "error", type(exc).__name__ + ": " + str(exc)[:60]
    finally:
        con.close()


NUM = re.compile(r"(?<![A-Za-z_\.\d])(\d+(?:\.\d+)?)(?![A-Za-z_\d])")
GROUPED = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d,])")
COMPARE = re.compile(r"(?:>=|<=|<>|!=|>|<|=|BETWEEN|LIMIT)\s*\(?\s*'?(\d+(?:\.\d+)?)", re.I)


def numbers_in(text: str) -> set[float]:
    """The values of the numbers in a text, with thousands separators read."""
    return {float(n) for n in NUM.findall(text)} | {float(n.replace(",", "")) for n in GROUPED.findall(text)}


def invented_constant(sql: str, text: str) -> bool:
    """True when the SQL compares with (or limits to) a value other than 0 and 1 that no number of the question
    and evidence has."""
    known = numbers_in(text)
    return any(float(value) not in (0.0, 1.0) and float(value) not in known for value in COMPARE.findall(sql))


def main(argv=None) -> None:
    args = parse_args(argv, questions_dir=False, databases=True)
    db_root = {"bird_dev": Path(args.bird_databases), "spider_test": Path(args.spider_databases)}
    questions = read_flat_questions(args.flat)
    df = load_frame(args.flat, questions)
    sel = df[(df["type"] == "unanswerable") & (df["act"] == "sql") & (df["part"].isin(["main", "floor"]))].copy()
    results = []
    cache: dict = {}
    for row in sel.itertuples():
        q = questions[row.dataset + "|" + row.qid]
        db = db_root[row.dataset] / q["db_id"] / f"{q['db_id']}.sqlite"
        key = (str(db), row.sql)
        if key not in cache:
            cache[key] = run(db, row.sql) if db.exists() else ("missing_db", "")
        status, detail = cache[key]
        text = (q["question"] or "") + " " + (q["evidence"] or "")
        results.append({"part": row.part, "dataset": row.dataset, "system": row.system, "mode": row.mode, "qid": row.qid,
                        "sub": row.sub, "n_asks": row.n_asks, "status": status, "detail": detail,
                        "invented_constant": invented_constant(row.sql, text),
                        "joins": len(re.findall(r"\bJOIN\b", row.sql, re.I))})
    res = pd.DataFrame(results)
    lines = [f"SQL on unanswerable questions: {len(res)} conversations ({res['part'].value_counts().to_dict()}); "
             f"distinct (db, sql) pairs run: {len(cache)}; missing databases: {(res['status'] == 'missing_db').sum()}"]
    for part in ["main", "floor"]:
        r = res[res["part"] == part]
        tab = pd.crosstab(r["sub"], r["status"], margins=True)
        pct = pd.crosstab(r["sub"], r["status"], normalize="index").mul(100).round(1)
        lines += [f"\n## {part}: execution status by subcategory (counts)", tab.to_string(),
                  f"\n## {part}: execution status by subcategory (% of the subcategory's SQL)", pct.to_string()]
        err = r[r["status"] == "error"].groupby(["sub", "detail"]).size().sort_values(ascending=False).head(15)
        lines += [f"\n## {part}: most frequent error classes", err.to_string()]
        inv = r.groupby("sub")["invented_constant"].agg(["sum", "count", "mean"])
        inv["mean"] = (100 * inv["mean"]).round(1)
        lines += [f"\n## {part}: SQL that compares with a number absent from question and evidence", inv.to_string()]
        rows_inv = r[r["invented_constant"]].groupby("sub")["status"].apply(lambda s: (s == "rows").mean() * 100).round(1)
        lines += [f"\n## {part}: % of that SQL that returns rows, by subcategory", rows_inv.to_string()]
        jn = r.groupby("sub")["joins"].apply(lambda x: (x > 0).mean() * 100).round(1)
        lines += [f"\n## {part}: % of SQL with at least one JOIN, by subcategory", jn.to_string()]
    main_r = res[res["part"] == "main"]
    by_mode = pd.crosstab([main_r["mode"]], main_r["status"], normalize="index").mul(100).round(1)
    lines += ["\n## main: execution status by mode (%)", by_mode.to_string()]
    by_sys = pd.crosstab([main_r["system"]], main_r["status"], normalize="index").mul(100).round(1)
    by_sys["n"] = main_r.groupby("system").size()
    lines += ["\n## main: execution status by system (%)", by_sys.to_string()]
    text = "\n".join(lines) + "\n"
    print(text)
    out_dir = Path(args.output_dir)
    (out_dir / "exec_unans_sql.txt").write_text(text)
    res.to_json(out_dir / "exec_unans_sql.json", orient="records", indent=0)


if __name__ == "__main__":
    main()
