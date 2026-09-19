"""
Migration cho local_database.db — thêm bảng/cột mới cho TSCV + CGV.
An toàn để chạy nhiều lần (idempotent): dùng CREATE TABLE IF NOT EXISTS,
và bắt lỗi "duplicate column" khi ALTER TABLE ADD COLUMN.

Chạy 1 lần:
    cd 2_Local_Edge_Node
    python migrate_db.py
"""

import sqlite3
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from configs.config import DB_FILE

DB_PATH = os.path.join(os.path.dirname(__file__), DB_FILE)


def _add_column_if_missing(conn, table, column, coltype):
    try:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {coltype}")
        print(f"  + đã thêm cột {table}.{column} ({coltype})")
    except sqlite3.OperationalError as e:
        if "duplicate column name" in str(e):
            print(f"  = cột {table}.{column} đã tồn tại, bỏ qua")
        else:
            raise


def migrate():
    print(f"Migrating: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)

    # --- atomic_facts: thêm domain + source_tier ---
    _add_column_if_missing(conn, "atomic_facts", "domain", "TEXT")
    _add_column_if_missing(conn, "atomic_facts", "source_tier", "TEXT")

    # --- chat_logs: thêm domain, num_sources_checked, confidence_percent ---
    _add_column_if_missing(conn, "chat_logs", "domain", "TEXT")
    _add_column_if_missing(conn, "chat_logs", "num_sources_checked", "INTEGER")
    _add_column_if_missing(conn, "chat_logs", "confidence_percent", "REAL")

    # --- textbook_passages: bảng mới cho CGV ---
    conn.execute('''
        CREATE TABLE IF NOT EXISTS textbook_passages (
            passage_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            text          TEXT NOT NULL,
            embedding     BLOB NOT NULL,
            subject       TEXT,
            grade         TEXT,
            textbook_name TEXT,
            publisher     TEXT,
            tier          INTEGER DEFAULT 1,
            source_doc    TEXT,
            created_at    DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    print("  = bảng textbook_passages sẵn sàng")

    # --- evidence_cache: bảng mới cho TSCV (NewsVerifier cũng tự tạo, ở đây để chắc chắn) ---
    conn.execute('''
        CREATE TABLE IF NOT EXISTS evidence_cache (
            claim_hash      TEXT PRIMARY KEY,
            claim_text      TEXT,
            candidates_json TEXT,
            fetched_at      REAL
        )
    ''')
    print("  = bảng evidence_cache sẵn sàng")

    conn.commit()
    conn.close()
    print("Migration hoàn tất.")


if __name__ == "__main__":
    migrate()
