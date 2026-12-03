# Survive, Somehow

**Your choices. Your chaos. Your survival.**

Current codebase version: **1.10.2**.

An AI-powered survival game where every decision matters. Face chaotic disaster scenarios, improvise with free-form actions, and discover whether your choices lead to survival or a spectacular failure.

Survive, Somehow combines a deterministic simulation engine with natural-language gameplay. The AI interprets what a player intends to do and can provide optional narration; the game engine remains authoritative for movement, inventory, hazards, damage, NPCs, rescues, and endings.

## The game

Choose a scenario, set the difficulty, and describe what you do in ordinary language. The world responds to your actions and continues to evolve as time passes. There is no fixed list of commands you must follow: try a sensible plan, improvise, use the environment, help other characters, or make a spectacularly poor decision.

| Scenario | Setting | Scenario ID |
| --- | --- | --- |
| **The Last Voyage** | A sinking cruise ship | `sinking_cruise_ship` |
| **Second Floor** | A high-rise building engulfed by fire | `highrise_fire` |
| **Fore! The Dead** | A zombie outbreak at a luxury golf resort | `zombie_apocalypse` |

Each scenario has its own locations, characters, objects, hazards, and mechanics, while sharing the same core engine and session system.

## Highlights

- **Free-form actions:** describe actions in natural language instead of choosing only from a fixed command list.
- **Deterministic world rules:** the engine validates actions and owns state changes; model output cannot directly rewrite game state.
- **Evolving situations:** time, difficulty, environmental hazards, and scenario-specific events shape each run.
- **Distinct scenario mechanics:** fire and smoke, ship flooding and rescue systems, and an outbreak with infection and horde pressure.
- **Survival reports:** completed runs include an outcome, score breakdown, event timeline, notable decisions, and a shareable report.
- **Browser and terminal play:** use the Next.js web client or the Python command-line interface.
- **Persistent sessions:** the web API stores session snapshots, turns, events, and final results in SQLite or PostgreSQL.

## How it works

The Python engine owns the canonical game state and validates every state transition. For free-text actions, an OpenAI model converts the player's request into a structured action plan. The backend resolves that plan against the current world, checks feasibility and resources, and applies only valid operations. Optional narration is generated from the resolved game events.

This separation keeps the game deterministic where it matters while allowing players to interact naturally. Engine-only simulations and automated tests do not require an OpenAI API call.

## Technology

- **Backend:** Python 3.11+, FastAPI, Pydantic
- **Game simulation:** scenario registry, mechanic plugins, deterministic event and world simulation
- **AI integration:** OpenAI API with structured outputs
- **Persistence:** SQLAlchemy, Alembic, SQLite, PostgreSQL
- **Frontend:** Next.js, React, TypeScript
- **Testing:** pytest, seeded scenario contracts, balance simulations, and cross-scenario playtests

## Quick start

### Requirements

- Python 3.11 or newer
- Node.js 20.9 or newer and npm
- An OpenAI API key for free-text AI gameplay in the web app or AI-enabled CLI

### 1. Set up the backend

Create and activate a virtual environment, then install the web and development dependencies:

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -e ".[web,dev]"
```

Copy the environment template and add an OpenAI API key to `.env` for AI gameplay:

```bash
cp .env.example .env
```

Apply the database migrations and start the API:

```bash
survive-somehow-db upgrade head
survive-somehow-api
```

The API is available at `http://127.0.0.1:8000`. Interactive API documentation is available at `http://127.0.0.1:8000/docs`. SQLite is used by default. PostgreSQL can be selected with `SURVIVE_SOMEHOW_DATABASE_URL`.

### 2. Set up the web client

In another terminal:

```bash
cd frontend
npm install
cp .env.example .env.local
npm run dev
```

Open `http://localhost:3000`. The frontend's `SURVIVE_SOMEHOW_BACKEND_URL` setting is server-side and defaults to the local FastAPI service.

### 3. Run from the terminal

The Python CLI can run without the web client or database. A deterministic run does not require an OpenAI key; add `--ai` to enable natural-language planning.

```bash
# Deterministic command-line game
python -m survive_somehow

# AI-enabled run using the default scenario
python -m survive_somehow --ai

# Select a scenario and difficulty
python -m survive_somehow --scenario-id zombie_apocalypse --ai --difficulty hard
```

## Tests and validation

Run the Python test suite from the repository root:

```bash
pytest
```

Run frontend checks from `frontend/`:

```bash
npm run typecheck
npm run build
```

Scenario tooling provides engine-only validation and seeded simulation commands. These do not make OpenAI requests:

```bash
python -m survive_somehow.scenario_tools list
python -m survive_somehow.scenario_tools validate sinking_cruise_ship
python -m survive_somehow.scenario_tools contracts highrise_fire
python -m survive_somehow.scenario_tools simulate zombie_apocalypse --samples 25 --seed-start 1
```

The maintained cross-scenario live-AI playtest suite is in [`playtests/cross-scenario/`](playtests/cross-scenario/README.md). Live playtests call the configured backend and may incur OpenAI usage.

## Repository layout

```text
survive-somehow/
├── docs/                         # Architecture, API, configuration, and scenario format
├── frontend/                     # Next.js browser client
├── playtests/                    # Maintained live playtest suites
├── src/survive_somehow/           # Python game engine and backend
│   ├── ai/                       # OpenAI planning, narration, and usage accounting
│   ├── api/                      # FastAPI application and request schemas
│   ├── database/                 # SQLAlchemy models, repository, and migrations
│   ├── mechanics/                # Scenario-specific mechanic plugins
│   └── scenarios/                # Manifest-based scenario bundles
└── tests/                        # Automated tests and regression fixtures
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [HTTP API](docs/API.md)
- [Configuration](docs/CONFIGURATION.md)
- [Scenario bundles](docs/SCENARIOS.md)
- [Web client](frontend/README.md)

## Security notes

Keep `.env`, API keys, database credentials, and generated playtest results out of source control. The browser never receives the OpenAI API key or a session's guest token; guest tokens are kept in HTTP-only cookies by the Next.js proxy.
