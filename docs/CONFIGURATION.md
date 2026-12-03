# Configuration

Configuration is read from environment variables. For local backend development, copy the root `.env.example` to `.env`. The FastAPI application and migration command load the root environment file.

## OpenAI

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | unset | API key used for natural-language action planning and optional narration/recaps |
| `OPENAI_TIMEOUT_SECONDS` | `90` | Request timeout |
| `OPENAI_REASONING_EFFORT` | `none` | Reasoning effort passed to the configured OpenAI model |
| `OPENAI_USAGE_LEDGER_PATH` | `~/.survive-somehow/openai_usage.json` | Optional path for the local usage-accounting ledger |

The AI integration is optional for deterministic engine play, scenario validation, and tests. The combined system and user prompt is limited to 22,000 characters. The local ledger is accounting-only: it does not block requests or enforce request-count or spending caps. Configure spending controls in the OpenAI Platform project.

## Database and API

| Variable | Default | Purpose |
| --- | --- | --- |
| `SURVIVE_SOMEHOW_DATABASE_URL` | `sqlite:///./survive_somehow.db` | SQLAlchemy database URL |
| `SURVIVE_SOMEHOW_RATE_LIMIT_CREATE_PER_MINUTE` | `10` | Session creation requests per client IP in a 60-second window |
| `SURVIVE_SOMEHOW_RATE_LIMIT_ACTIONS_PER_MINUTE` | `30` | Action submissions per client IP in a 60-second window |
| `SURVIVE_SOMEHOW_RATE_LIMIT_READS_PER_MINUTE` | `120` | Read requests per client IP in a 60-second window |
| `SURVIVE_SOMEHOW_CORS_ORIGINS` | unset | Comma-separated trusted browser origins; CORS is disabled when unset |

A PostgreSQL URL can use the `postgresql+psycopg://` SQLAlchemy dialect. Apply migrations with `survive-somehow-db upgrade head`.

## Frontend

The Next.js server-side proxy uses `SURVIVE_SOMEHOW_BACKEND_URL`, which defaults to `http://127.0.0.1:8000`. Set it in `frontend/.env.local` when the backend is hosted elsewhere. Do not prefix this variable with `NEXT_PUBLIC_`: the backend address should remain a server-side setting.

The OpenAI API key and guest-session credentials must never be exposed to browser JavaScript.
