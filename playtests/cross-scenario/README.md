# Cross-Scenario Live Playtests

This suite exercises shared gameplay interpretation and reporting paths across all three registered scenarios. It contains five cases and 50 prewritten player inputs.

## Coverage

| Scenario | Cases | Focus |
| --- | --- | --- |
| Fore! The Dead (`zombie_apocalypse`) | 3 | Cold-storage barricade and deadline, outbreak waves, golf-cart crash and outbreak aftermath |
| The Last Voyage (`sinking_cruise_ship`) | 1 | Compound wait and nearby-exit inspection, followed by local interaction and movement |
| Second Floor (`highrise_fire`) | 1 | Compound wait and nearby-exit inspection, followed by adjacent movement |

The tests use independent sessions. They cover common action interpretation and reporting behavior as well as scenario-specific interactions.

## Preview

With the repository's Python environment active, preview the cases without contacting the API or OpenAI:

```bash
python playtests/cross-scenario/run_playtests.py --dry-run
```

## Live execution

Start the backend with the required database migrations applied and configure `OPENAI_API_KEY`. Then run:

```bash
python playtests/cross-scenario/run_playtests.py
```

The runner asks for confirmation before submitting live actions. Run an individual case with `--case <case_id>`, or filter by scenario with `--scenario <scenario_id>`. The API address defaults to `http://127.0.0.1:8000`; override it with `--base-url` or `SURVIVE_SOMEHOW_API_URL`. Difficulty can be set with `--difficulty easy|normal|hard|absolutely_unfair`.

Live actions may incur OpenAI API usage. The suite does not request optional narration or end-of-run AI recaps.

## Output

Results are written under `playtest-results/cross-scenario/` by default, with a timestamped run directory and ZIP archive. The runner excludes guest tokens and redacts API-key-like strings from saved text. Do not add `.env` files, API keys, or database credentials to playtest archives.
