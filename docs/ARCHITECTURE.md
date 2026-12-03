# Architecture

Survive, Somehow is split into a deterministic game engine, scenario-owned mechanics, AI adapters, an application/session layer, persistence, and presentation clients. The engine is the authority for game state. AI-generated plans and narration are inputs to the application layer, not direct state mutations.

## Runtime overview

```text
Next.js browser client / Python CLI
                 |
                 v
          FastAPI application
                 |
                 v
       GameSessionService
                 |
         +-------+-------+
         |               |
         v               v
   GameSession      SessionRepository
         |           - in-memory (CLI)
         v           - SQLAlchemy (API)
     GameEngine
         |
    +----+----------------------+
    |                           |
    v                           v
Scenario mechanics        Generic world simulation
    |                           |
    +-----------+---------------+
                |
                v
       Validated state changes
                |
                v
          Turn / result
```

## Game engine

`engine.py` owns canonical game transitions, time advancement, movement, inventory and resource accounting, hazards, event scheduling, scoring, and terminal conditions. Domain models in `models.py` define the world, player, scenario, action, event, and result contracts. The engine does not call the OpenAI API and can run in deterministic simulations and tests.

`world_simulation.py` resolves general physical and semantic interactions. It checks entity references, local routes, affordances, tools, methods, resource availability, and multi-operation action plans before applying validated mutations. `world_physics.py` contains shared physical-feasibility helpers.

## Scenario registry and mechanics

Scenario content is stored in manifest-based JSON bundles under `src/survive_somehow/scenarios/`. `scenario_registry.py` discovers and validates those bundles. Each manifest identifies the scenario, content version, metadata, required mechanics, and optional simulation policies.

Scenario-specific behavior is implemented through the mechanic plugin contract in `mechanics/`. Plugins own their unique hazards, special interactions, dynamic-event behavior, and contextual guidance. The generic engine and world simulator do not need scenario-specific branches for every object or location.

The currently registered scenarios are `sinking_cruise_ship`, `highrise_fire`, and `zombie_apocalypse`.

## AI boundary

The AI adapter in `ai/` uses OpenAI structured outputs to interpret free-text actions. The resulting plan is validated and resolved against the current scenario and state before it can affect the game. If planning fails, the backend returns an error or a safe fallback; it does not accept arbitrary model-authored state.

Narration and end-of-run recaps are optional. Narration is generated from engine outcomes, and the deterministic result report can be produced without a recap request.

The combined system and user prompt has a 22,000-character ceiling. Local usage tracking records estimates and provider-reported usage; it is accounting-only and does not enforce request-count or spending caps. OpenAI Platform project limits remain the provider-side spending controls.

## Sessions and persistence

`session.py` provides `GameSession` and `GameSessionService`. Each session owns one engine and validates turn progression. The API uses a SQLAlchemy-backed repository to persist session snapshots, accepted turns, events, and final results. Alembic manages schema migrations. SQLite is the local default; PostgreSQL is supported.

The API applies guest-session ownership checks, idempotency for action submissions, request-size protections, and database-backed rate limiting. The CLI uses an in-memory repository and does not require the database.

## Presentation clients

The FastAPI layer exposes scenario discovery, session lifecycle, action submission, event history, results, and shareable reports. The Next.js client calls it through a same-origin route proxy. The proxy keeps guest tokens in HTTP-only cookies and keeps the backend URL server-side.

The terminal client uses the same session and engine interfaces. It does not maintain a separate set of gameplay rules.

## Quality assurance

The test suite includes unit tests, gameplay regressions, API/persistence tests, scenario contracts, seeded simulations, balance checks, and playtest-data checks. Engine-only tests and simulations do not make OpenAI calls. The live cross-scenario playtest suite is maintained separately under `playtests/`.
