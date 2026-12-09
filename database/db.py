"""Thin database access layer.

Only standard SQL (CREATE TABLE / INSERT / SELECT with named parameters) is
used so that the layer can be pointed at PostgreSQL later by replacing the
connection factory (e.g. with SQLAlchemy / psycopg) without touching the
analytical modules, which only exchange pandas DataFrames and dicts.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd

import config


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def session(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def insert_many(conn: sqlite3.Connection, table: str, rows: Iterable[dict]) -> int:
    rows = list(rows)
    if not rows:
        return 0
    cols = list(rows[0].keys())
    sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join(':' + c for c in cols)})"
    payload = [{c: _adapt(r.get(c)) for c in cols} for r in rows]
    conn.executemany(sql, payload)
    return len(rows)


def _adapt(value):
    import datetime as _dt

    if isinstance(value, (_dt.date, _dt.datetime)):
        return value.isoformat()
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return value.item()  # numpy scalar
        except Exception:
            return value
    return value


def read_df(sql: str, params: dict | tuple | None = None, db_path: Path | str | None = None) -> pd.DataFrame:
    with session(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def table_count(table: str, db_path: Path | str | None = None) -> int:
    try:
        with session(db_path) as conn:
            return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    except sqlite3.OperationalError:
        return 0
