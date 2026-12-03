# Scenario bundles

The scenario registry discovers content bundles from `src/survive_somehow/scenarios/`. A bundle is a directory containing a `manifest.json`, a scenario definition JSON file, and optionally a simulation-policy JSON file.

## Registered scenarios

| Scenario ID | Player-facing title | Mechanic plugin |
| --- | --- | --- |
| `sinking_cruise_ship` | The Last Voyage | `ship_sinking` |
| `highrise_fire` | Second Floor | `highrise_fire` |
| `zombie_apocalypse` | Fore! The Dead | `zombie_outbreak` |

## Bundle contents

A manifest defines stable scenario identity, bundle/content version, player-facing metadata, the scenario definition file, required mechanic IDs, and an optional simulation-policy file. The scenario definition contains the starting state, map and connections, locations, items, objects, NPCs, recipes, hazards, scoring, and mechanic-specific configuration.

Simulation policies are declarative, seeded action sequences used by the engine-only scenario simulation harness. They do not call OpenAI.

## Validation

Use the scenario tooling from the repository root:

```bash
python -m survive_somehow.scenario_tools list
python -m survive_somehow.scenario_tools validate sinking_cruise_ship
python -m survive_somehow.scenario_tools contracts highrise_fire
python -m survive_somehow.scenario_tools simulate zombie_apocalypse --samples 25 --seed-start 1
```

Validation checks manifest/content consistency, required mechanic registration, safe bundle paths, location reachability, content references, initialization, serialization, session isolation, and seeded reproducibility.

## Adding a scenario

1. Add a bundle directory with a manifest and scenario definition JSON.
2. Reuse existing mechanics where their behavior fits, or implement a mechanic plugin in `src/survive_somehow/mechanics/`.
3. Declare required mechanics in the manifest and provide simulation policies for important paths.
4. Run bundle validation, contract checks, seeded simulations, and the automated test suite.
5. Add playtest coverage for scenario-specific behavior and shared systems the change touches.

Scenario content is data. Bundles do not dynamically import Python code. Mechanic implementations remain trusted application code registered through the mechanic registry.
