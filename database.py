"""
database.py — PostgreSQL data layer using SQLAlchemy Core.

Replaces flat-file JSON/CSV storage with PostgreSQL tables.
Expects DATABASE_URL environment variable (provided by Railway Postgres plugin).
"""

import csv
import io
import json
import logging
import os
import zipfile
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    create_engine,
    MetaData,
    Table,
    Column,
    Integer,
    Float,
    String,
    Text,
    Boolean,
    DateTime,
    UniqueConstraint,
    ForeignKey,
    select,
    insert,
    update,
    delete,
    func,
)
from sqlalchemy import JSON

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Engine setup
# ---------------------------------------------------------------------------

DATABASE_URL = os.environ.get("DATABASE_URL", "")
DEBUG_UI = os.environ.get("DEBUG_UI", "").lower() in ("1", "true", "yes")

# Railway gives postgres:// but SQLAlchemy 2.0 requires postgresql://
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

# Use JSONB on PostgreSQL for indexing; fall back to generic JSON for SQLite
if DATABASE_URL and "postgresql" in DATABASE_URL:
    from sqlalchemy.dialects.postgresql import JSONB
else:
    JSONB = JSON  # type: ignore[misc,assignment]

if DATABASE_URL:
    engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=5)
elif DEBUG_UI:
    engine = create_engine("sqlite:///:memory:")
    log.info("DEBUG_UI: using in-memory SQLite database")
else:
    engine = None

metadata_obj = MetaData()

# ---------------------------------------------------------------------------
# Table definitions
# ---------------------------------------------------------------------------

users_table = Table(
    "users",
    metadata_obj,
    Column("id", Integer, primary_key=True),
    Column("token", String(50), unique=True, nullable=False, index=True),
    Column("user_id", String(20), nullable=False),
    Column("name", String(255), nullable=False),
    Column("num_queries", Integer, nullable=False, default=3),
    Column("pre_task_questions", JSONB, nullable=False),
    Column("created_at", DateTime, default=datetime.utcnow),
)

results_table = Table(
    "results",
    metadata_obj,
    Column("id", Integer, primary_key=True),
    Column("token", String(50), ForeignKey("users.token"), unique=True, nullable=False),
    Column("user_id", String(20), nullable=False),
    Column("pre_task_answers", JSONB, server_default="{}"),
    Column("intro_seen", Boolean, nullable=False, server_default="false"),
    Column("completed", Boolean, nullable=False, default=False),
    Column("created_at", DateTime, default=datetime.utcnow),
    Column("updated_at", DateTime, default=datetime.utcnow, onupdate=datetime.utcnow),
)

annotations_table = Table(
    "annotations",
    metadata_obj,
    Column("id", Integer, primary_key=True),
    Column("token", String(50), ForeignKey("results.token"), nullable=False),
    Column("query_index", Integer, nullable=False),
    Column("query", Text, nullable=False),
    Column("summaries", JSONB, nullable=False),
    Column("annotation_metadata", JSONB, server_default="{}"),
    Column("paper_ids", JSONB, server_default="[]"),
    Column("round1_ab", String(1), nullable=False),
    Column("round1_cd", String(1), nullable=False),
    Column("final", String(1), nullable=False),
    Column("feedback", JSONB, nullable=True),
    Column("page_time_seconds", Float, nullable=True),
    Column("rag_time_seconds", Float, nullable=True),
    Column("timestamp", DateTime, nullable=False),
    UniqueConstraint("token", "query_index"),
)

rag_attempts_table = Table(
    "rag_attempts",
    metadata_obj,
    Column("id", Integer, primary_key=True),
    Column("token", String(50), ForeignKey("results.token"), nullable=False),
    Column("query_index", Integer, nullable=False),
    Column("attempt_count", Integer, nullable=False, default=0),
    UniqueConstraint("token", "query_index"),
)


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


def init_db():
    """Create tables if they don't exist, and add any new columns. Safe to call on every startup."""
    if engine is None:
        raise RuntimeError(
            "DATABASE_URL is not set. Set DATABASE_URL for PostgreSQL, "
            "or set DEBUG_UI=1 to use an in-memory SQLite database."
        )
    metadata_obj.create_all(engine)

    # Auto-migrate: add any columns defined in metadata but missing from the live DB.
    # Skip for SQLite (in-memory DB is always fresh, no migration needed).
    if "sqlite" in engine.url.drivername:
        log.info("SQLite in-memory database created (no migration needed)")
        return

    from sqlalchemy import inspect as sa_inspect, text
    insp = sa_inspect(engine)
    for table in metadata_obj.sorted_tables:
        existing_cols = {c["name"] for c in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name in existing_cols:
                continue
            # Build ALTER TABLE ADD COLUMN DDL
            col_type = col.type.compile(engine.dialect)
            nullable = "NULL" if col.nullable else "NOT NULL"
            default_clause = ""
            if col.server_default is not None:
                default_clause = f" DEFAULT {col.server_default.arg}"
            elif not col.nullable and col.default is not None:
                # Use Python-level default as a server default for the ALTER
                val = col.default.arg
                if callable(val):
                    # Skip callable defaults (e.g. datetime.utcnow) — can't express in DDL
                    nullable = "NULL"  # allow NULL so existing rows aren't broken
                elif isinstance(val, bool):
                    default_clause = f" DEFAULT {'true' if val else 'false'}"
                elif isinstance(val, (int, float)):
                    default_clause = f" DEFAULT {val}"
                else:
                    default_clause = f" DEFAULT '{val}'"
            ddl = f'ALTER TABLE {table.name} ADD COLUMN "{col.name}" {col_type} {nullable}{default_clause}'
            with engine.begin() as conn:
                conn.execute(text(ddl))
            log.info("Migrated: added column %s to table %s", col.name, table.name)

    log.info("Database tables verified/created")


# ---------------------------------------------------------------------------
# User operations
# ---------------------------------------------------------------------------


def get_user(token: str) -> Optional[dict]:
    """Get a single user by token. Returns dict or None."""
    with engine.connect() as conn:
        row = conn.execute(
            select(users_table).where(users_table.c.token == token)
        ).fetchone()
    if not row:
        return None
    return {
        "user_id": row.user_id,
        "name": row.name,
        "num_queries": row.num_queries,
        "pre_task_questions": row.pre_task_questions,
    }


def load_users() -> dict:
    """Return all users as a dict keyed by token (same shape as old users.json)."""
    with engine.connect() as conn:
        rows = conn.execute(select(users_table)).fetchall()
    result = {}
    for row in rows:
        result[row.token] = {
            "user_id": row.user_id,
            "name": row.name,
            "num_queries": row.num_queries,
            "pre_task_questions": row.pre_task_questions,
        }
    return result


def add_user(
    token: str,
    user_id: str,
    name: str,
    num_queries: int,
    pre_task_questions: list,
) -> None:
    """Insert a new user."""
    with engine.begin() as conn:
        conn.execute(
            insert(users_table).values(
                token=token,
                user_id=user_id,
                name=name,
                num_queries=num_queries,
                pre_task_questions=pre_task_questions,
            )
        )


def count_users() -> int:
    """Return total number of users."""
    with engine.connect() as conn:
        return conn.execute(select(func.count()).select_from(users_table)).scalar()


def user_exists(token: str) -> bool:
    """Check if a token exists without loading the full user."""
    with engine.connect() as conn:
        row = conn.execute(
            select(users_table.c.token).where(users_table.c.token == token)
        ).fetchone()
    return row is not None


# ---------------------------------------------------------------------------
# Result / annotation operations
# ---------------------------------------------------------------------------


def load_result(token: str) -> dict:
    """Load result + annotations for a token. Returns same shape as old {token}.json."""
    with engine.connect() as conn:
        result_row = conn.execute(
            select(results_table).where(results_table.c.token == token)
        ).fetchone()
        if not result_row:
            return {}

        ann_rows = conn.execute(
            select(annotations_table)
            .where(annotations_table.c.token == token)
            .order_by(annotations_table.c.query_index)
        ).fetchall()

    annotations = []
    for a in ann_rows:
        annotations.append(
            {
                "query_index": a.query_index,
                "query": a.query,
                "summaries": a.summaries,
                "metadata": a.annotation_metadata,
                "paper_ids": a.paper_ids,
                "round1_ab": a.round1_ab,
                "round1_cd": a.round1_cd,
                "final": a.final,
                "feedback": a.feedback,
                "page_time_seconds": a.page_time_seconds,
                "rag_time_seconds": a.rag_time_seconds,
                "timestamp": a.timestamp.isoformat() + "Z" if a.timestamp else "",
            }
        )
    return {
        "user_id": result_row.user_id,
        "token": token,
        "intro_seen": result_row.intro_seen,
        "pre_task_answers": result_row.pre_task_answers or {},
        "annotations": annotations,
        "completed": result_row.completed,
    }


def save_result(token: str, data: dict) -> None:
    """Upsert result row and sync annotations (delete + re-insert) in one transaction."""
    with engine.begin() as conn:
        existing = conn.execute(
            select(results_table.c.token).where(results_table.c.token == token)
        ).fetchone()

        if existing:
            conn.execute(
                update(results_table)
                .where(results_table.c.token == token)
                .values(
                    intro_seen=data.get("intro_seen", False),
                    pre_task_answers=data.get("pre_task_answers", {}),
                    completed=data.get("completed", False),
                    updated_at=datetime.now(timezone.utc),
                )
            )
        else:
            conn.execute(
                insert(results_table).values(
                    token=token,
                    user_id=data.get("user_id", ""),
                    intro_seen=data.get("intro_seen", False),
                    pre_task_answers=data.get("pre_task_answers", {}),
                    completed=data.get("completed", False),
                )
            )

        # Sync annotations: delete existing, re-insert all
        conn.execute(
            delete(annotations_table).where(annotations_table.c.token == token)
        )
        for ann in data.get("annotations", []):
            ts = ann.get("timestamp", "")
            if isinstance(ts, str) and ts:
                ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            elif not ts:
                ts = datetime.now(timezone.utc)
            conn.execute(
                insert(annotations_table).values(
                    token=token,
                    query_index=ann["query_index"],
                    query=ann["query"],
                    summaries=ann["summaries"],
                    annotation_metadata=ann.get("metadata", {}),
                    paper_ids=ann.get("paper_ids", []),
                    round1_ab=ann["round1_ab"],
                    round1_cd=ann["round1_cd"],
                    final=ann["final"],
                    feedback=ann.get("feedback"),
                    page_time_seconds=ann.get("page_time_seconds"),
                    rag_time_seconds=ann.get("rag_time_seconds"),
                    timestamp=ts,
                )
            )


# ---------------------------------------------------------------------------
# RAG attempt tracking
# ---------------------------------------------------------------------------


def get_rag_attempts(token: str, query_index: int) -> int:
    """Return the number of RAG attempts for a given token and query index."""
    with engine.connect() as conn:
        row = conn.execute(
            select(rag_attempts_table.c.attempt_count).where(
                (rag_attempts_table.c.token == token)
                & (rag_attempts_table.c.query_index == query_index)
            )
        ).fetchone()
    return row.attempt_count if row else 0


def increment_rag_attempts(token: str, query_index: int) -> int:
    """Increment and return the RAG attempt count for a given token and query index."""
    with engine.begin() as conn:
        row = conn.execute(
            select(rag_attempts_table.c.attempt_count).where(
                (rag_attempts_table.c.token == token)
                & (rag_attempts_table.c.query_index == query_index)
            )
        ).fetchone()
        if row:
            new_count = row.attempt_count + 1
            conn.execute(
                update(rag_attempts_table)
                .where(
                    (rag_attempts_table.c.token == token)
                    & (rag_attempts_table.c.query_index == query_index)
                )
                .values(attempt_count=new_count)
            )
        else:
            new_count = 1
            conn.execute(
                insert(rag_attempts_table).values(
                    token=token, query_index=query_index, attempt_count=1
                )
            )
    return new_count


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

CSV_FIELDNAMES = [
    "user_id",
    "token",
    "query_index",
    "query",
    "summary_a",
    "summary_b",
    "summary_c",
    "summary_d",
    "model_a",
    "model_b",
    "model_c",
    "model_d",
    "has_pq_a",
    "has_pq_b",
    "has_pq_c",
    "has_pq_d",
    "round1_ab",
    "round1_cd",
    "final",
    "feedback_round1_ab",
    "feedback_round1_cd",
    "feedback_final",
    "page_time_seconds",
    "rag_time_seconds",
    "timestamp",
]


def generate_csv_for_token(token: str) -> str:
    """Generate CSV string for a single token's results."""
    data = load_result(token)
    annotations = data.get("annotations", [])
    if not annotations:
        return ""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDNAMES)
    writer.writeheader()
    for ann in annotations:
        meta = ann.get("metadata", {})
        writer.writerow(
            {
                "user_id": data.get("user_id", ""),
                "token": token,
                "query_index": ann.get("query_index", ""),
                "query": ann.get("query", ""),
                "summary_a": ann.get("summaries", {}).get("A", ""),
                "summary_b": ann.get("summaries", {}).get("B", ""),
                "summary_c": ann.get("summaries", {}).get("C", ""),
                "summary_d": ann.get("summaries", {}).get("D", ""),
                "model_a": meta.get("A", {}).get("model", ""),
                "model_b": meta.get("B", {}).get("model", ""),
                "model_c": meta.get("C", {}).get("model", ""),
                "model_d": meta.get("D", {}).get("model", ""),
                "has_pq_a": meta.get("A", {}).get("has_pre_question", ""),
                "has_pq_b": meta.get("B", {}).get("has_pre_question", ""),
                "has_pq_c": meta.get("C", {}).get("has_pre_question", ""),
                "has_pq_d": meta.get("D", {}).get("has_pre_question", ""),
                "round1_ab": ann.get("round1_ab", ""),
                "round1_cd": ann.get("round1_cd", ""),
                "final": ann.get("final", ""),
                "feedback_round1_ab": (ann.get("feedback") or {}).get("round1_ab", ""),
                "feedback_round1_cd": (ann.get("feedback") or {}).get("round1_cd", ""),
                "feedback_final": (ann.get("feedback") or {}).get("final", ""),
                "page_time_seconds": ann.get("page_time_seconds", ""),
                "rag_time_seconds": ann.get("rag_time_seconds", ""),
                "timestamp": ann.get("timestamp", ""),
            }
        )
    return buf.getvalue()


def generate_export_zip() -> io.BytesIO:
    """Build a ZIP with users.json + results/*.json + results/*.csv in memory."""
    users = load_users()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("users.json", json.dumps(users, indent=2))
        for token in users:
            result = load_result(token)
            if result:
                zf.writestr(f"results/{token}.json", json.dumps(result, indent=2))
                csv_str = generate_csv_for_token(token)
                if csv_str:
                    zf.writestr(f"results/{token}.csv", csv_str)
    buf.seek(0)
    return buf
