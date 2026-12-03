"""SQLAlchemy engine construction shared by API and migration tooling."""

from __future__ import annotations

import os
from sqlalchemy import Engine, create_engine, event


def default_database_url() -> str:
    return os.getenv("SURVIVE_SOMEHOW_DATABASE_URL", "sqlite:///./survive_somehow.db").strip()


def create_database_engine(database_url: str | None = None) -> Engine:
    url = database_url or default_database_url()
    if not url:
        raise ValueError("SURVIVE_SOMEHOW_DATABASE_URL cannot be empty")
    connect_args = {"check_same_thread": False, "timeout": 30} if url.startswith("sqlite") else {}
    engine = create_engine(url, future=True, pool_pre_ping=True, connect_args=connect_args)

    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine
