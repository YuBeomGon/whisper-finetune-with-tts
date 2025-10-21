from typing import Any, Dict, List
from sqlalchemy import create_engine, text


def get_engine(database_url: str):
    return create_engine(database_url)


def fetch_with_skip_locked(engine, table: str, pk_column: str, where_predicate: str, limit: int, set_status_sql: str) -> List[Dict[str, Any]]:
    """Generic FOR UPDATE SKIP LOCKED fetch that also updates status.

    set_status_sql should be an UPDATE ... FROM target_rows ... RETURNING ...
    """
    with engine.connect() as conn:
        with conn.begin():
            df = conn.execute(text(set_status_sql)).mappings().all()
            return [dict(row) for row in df]


def bulk_update_status(engine, table: str, pk_column: str, status_rows: List[Dict[str, Any]]):
    if not status_rows:
        return
    upd = text(f"UPDATE {table} SET status = :new_status WHERE {pk_column} = :record_id")
    with engine.begin() as conn:
        conn.execute(upd, status_rows)


