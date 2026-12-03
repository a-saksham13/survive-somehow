# HTTP API

The FastAPI service is exposed at `http://127.0.0.1:8000` by default. Interactive OpenAPI documentation is available at `/docs`.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service health check |
| `GET` | `/scenarios` | List registered scenarios |
| `POST` | `/sessions` | Create a game session |
| `GET` | `/sessions/{session_id}` | Read current session state |
| `POST` | `/sessions/{session_id}/actions` | Submit a structured or free-text action |
| `GET` | `/sessions/{session_id}/events` | Read the accepted event history |
| `GET` | `/sessions/{session_id}/result` | Read a terminal game result |
| `GET` | `/sessions/{session_id}/report` | Read the survival report |
| `GET` | `/sessions/{session_id}/report/share` | Render the shareable HTML report |
| `POST` | `/sessions/{session_id}/report/recap` | Generate an optional AI recap for a completed run |

## Session ownership

Creating a session returns a guest token. Subsequent session-scoped requests require that token in the `X-Guest-Token` header. The Next.js proxy stores it in an HTTP-only cookie and forwards it server-side; browser application code does not receive the token.

## Action idempotency

`POST /sessions/{session_id}/actions` requires an `Idempotency-Key` header and the expected current turn number. Repeating a request with the same key and request body replays the committed response rather than applying the turn twice.

## Rate limits and request protections

The API applies per-client-IP rate limits to session creation, action submissions, and reads. Defaults and environment variable names are documented in [Configuration](CONFIGURATION.md). Request-body limits and security response headers are also applied by the API middleware.

## Persistence

The API persists versioned session snapshots, accepted turn/event records, and terminal results through SQLAlchemy. Alembic migrations are applied with:

```bash
survive-somehow-db upgrade head
```

SQLite is the default local database. PostgreSQL is supported through `SURVIVE_SOMEHOW_DATABASE_URL`.
