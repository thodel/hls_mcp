#!/usr/bin/env python3
"""
fix_life_dates.py — put birth and death back in order in an existing hls.db.

    python fix_life_dates.py --db /data/hls.db --dry-run
    python fix_life_dates.py --db /data/hls.db

The HLS CSV export swaps bio.birth_date and bio.death_date for about a thousand
persons (Hans Waldmann, 018054: birth 1489-04-06, death 1435). build_db.py now
checks every pair against the article's lead (life_dates.py); this script does
the same to a database built before that fix, in place, so the semantic index
in the same file is kept and nothing is embedded again.

It reads content_html from the articles table — the CSV is not needed — and
updates articles.birth_date/death_date and persons.birth_date/death_date in one
transaction. Idempotent: a corrected pair is in order and is not touched again.

The operator backs the database up first (cp hls.db hls.db.pre-life-dates); this
script does not. The server may keep running: it opens the database read-only
and the change is one short write transaction.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys

from life_dates import reconcile


def corrections(conn: sqlite3.Connection) -> list[tuple[str, str, str]]:
    """(article_id, birth, death) for every article whose pair must be swapped."""
    out = []
    rows = conn.execute(
        "SELECT id, birth_date, death_date, content_html FROM articles "
        "WHERE COALESCE(birth_date, '') <> '' AND COALESCE(death_date, '') <> ''")
    for aid, birth, death, html in rows:
        new_birth, new_death = reconcile(birth, death, html)
        if (new_birth, new_death) != (birth, death):
            out.append((aid, new_birth, new_death))
    return out


def apply(conn: sqlite3.Connection, fixes: list[tuple[str, str, str]]) -> tuple[int, int]:
    """Write the corrections in one transaction. Returns (articles, persons) changed."""
    conn.isolation_level = None
    conn.execute("BEGIN")
    try:
        n_art = n_per = 0
        for aid, birth, death in fixes:
            n_art += conn.execute(
                "UPDATE articles SET birth_date = ?, death_date = ? WHERE id = ?",
                (birth, death, aid)).rowcount
            n_per += conn.execute(
                "UPDATE persons SET birth_date = ?, death_date = ? WHERE article_id = ?",
                (birth, death, aid)).rowcount
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return n_art, n_per


def inverted(conn: sqlite3.Connection) -> int:
    """Persons whose death year lies before their birth year."""
    return conn.execute(
        "SELECT COUNT(*) FROM persons "
        "WHERE COALESCE(birth_date, '') <> '' AND COALESCE(death_date, '') <> '' "
        "AND CAST(death_date AS INTEGER) < CAST(birth_date AS INTEGER)").fetchone()[0]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default=os.environ.get("HLS_DB", "/data/hls.db"))
    parser.add_argument("--dry-run", action="store_true",
                        help="count and show the corrections, write nothing")
    args = parser.parse_args(argv)

    if not os.path.exists(args.db):
        print(f"ERROR: database not found at {args.db}", file=sys.stderr)
        return 1

    if args.dry_run:
        conn = sqlite3.connect(f"file:{os.path.abspath(args.db)}?mode=ro", uri=True)
    else:
        conn = sqlite3.connect(args.db)
    try:
        print(f"persons with death before birth: {inverted(conn):,}")
        fixes = corrections(conn)
        print(f"pairs to swap: {len(fixes):,}")
        for aid, birth, death in fixes[:10]:
            print(f"  {aid}: birth {birth}, death {death}")
        if args.dry_run or not fixes:
            return 0
        n_art, n_per = apply(conn, fixes)
        print(f"swapped: {n_art:,} articles, {n_per:,} persons")
        print(f"persons with death before birth: {inverted(conn):,}")
        check = conn.execute("PRAGMA integrity_check").fetchone()[0]
        print(f"integrity_check: {check}")
        if check != "ok":
            return 2
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
