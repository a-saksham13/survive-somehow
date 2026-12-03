"""Scenario bundle manifests, discovery, registration and loading.

A scenario bundle is a directory containing a ``manifest.json`` and the JSON
content file named by ``content_file``. The registry validates both metadata
and content before making a scenario available to gameplay.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Literal

from pydantic import Field, ValidationError, field_validator, model_validator

from .mechanics import DEFAULT_MECHANIC_REGISTRY, MechanicRegistry
from .models import ScenarioDefinition, StrictModel


SCENARIO_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
MANIFEST_FILENAME = "manifest.json"
MAX_SCENARIO_CONTENT_BYTES = 5 * 1024 * 1024


class ScenarioRegistryError(ValueError):
    """A scenario bundle could not be discovered, validated or loaded."""


class ScenarioManifest(StrictModel):
    schema_version: Literal[1] = 1
    id: str = Field(min_length=2, max_length=64)
    version: int = Field(ge=1)
    title: str = Field(min_length=1, max_length=160)
    category: str = Field(default="disaster", min_length=1, max_length=60)
    description: str = Field(default="", max_length=1000)
    content_file: str = Field(default="scenario.json", min_length=1, max_length=240)
    mechanics: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list, max_length=24)
    simulation_policies_file: str | None = Field(default=None, max_length=240)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if not SCENARIO_ID_PATTERN.fullmatch(value):
            raise ValueError("Scenario ID must be a lowercase snake_case identifier")
        return value

    @field_validator("content_file", "simulation_policies_file")
    @classmethod
    def validate_relative_content_path(cls, value: str | None) -> str | None:
        if value is None:
            return value
        # Use portable manifest paths regardless of the host OS. Backslashes
        # and drive prefixes are rejected so a bundle has the same meaning on
        # Windows, macOS and Linux. Forward-slash relative paths are portable.
        normalized = value.replace("\\", "/")
        parts = normalized.split("/")
        if (
            "\\" in value or normalized.startswith("/")
            or re.match(r"^[A-Za-z]:", normalized)
            or ".." in parts or not normalized or any(part in {"", "."} for part in parts)
        ):
            raise ValueError("Bundle file paths must be clean relative paths without parent traversal")
        if Path(normalized).suffix.casefold() != ".json":
            raise ValueError("Scenario bundle content files must use the .json extension")
        return value

    @field_validator("mechanics")
    @classmethod
    def validate_mechanics(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("Mechanic IDs in a manifest cannot contain duplicates")
        if any(not item.strip() for item in value):
            raise ValueError("Mechanic IDs cannot be empty")
        return value

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, value: list[str]) -> list[str]:
        normalized = [item.strip().casefold() for item in value]
        if any(not item for item in normalized):
            raise ValueError("Scenario tags cannot be empty")
        if len(normalized) != len(set(normalized)):
            raise ValueError("Scenario tags cannot contain duplicates")
        return normalized


class ScenarioSummary(StrictModel):
    id: str
    version: int
    title: str
    category: str
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    mechanic_ids: list[str] = Field(default_factory=list)
    bundle_path: str


class _ScenarioEntry:
    def __init__(self, bundle_path: Path, manifest: ScenarioManifest):
        self.bundle_path = bundle_path
        self.manifest = manifest


class ScenarioRegistry:
    """Discover and load validated scenario bundles from one or more roots."""

    def __init__(
        self,
        roots: Iterable[str | Path] | None = None,
        *,
        mechanic_registry: MechanicRegistry | None = None,
        discover: bool = True,
    ) -> None:
        selected_roots = [Path(__file__).parent / "scenarios"] if roots is None else list(roots)
        self.roots = [Path(root).expanduser().resolve() for root in selected_roots]
        self.mechanic_registry = mechanic_registry or DEFAULT_MECHANIC_REGISTRY
        self._entries: dict[str, _ScenarioEntry] = {}
        if discover:
            self.discover()

    def discover(self) -> tuple[str, ...]:
        """Discover immediate child bundles under configured roots.

        Discovery is explicit and repeatable. Duplicate scenario IDs are errors
        rather than silently choosing whichever directory happens to be first.
        """
        found: dict[str, _ScenarioEntry] = {}
        for root in self.roots:
            if not root.exists():
                continue
            if not root.is_dir():
                raise ScenarioRegistryError(f"Scenario root is not a directory: {root}")
            for bundle in sorted(root.iterdir()):
                if not bundle.is_dir():
                    continue
                bundle_resolved = bundle.resolve()
                if not bundle_resolved.is_relative_to(root.resolve()):
                    raise ScenarioRegistryError(
                        f"Scenario bundle directory resolves outside its configured root: {bundle}"
                    )
                manifest_path = bundle / MANIFEST_FILENAME
                if not manifest_path.is_file():
                    continue
                if not manifest_path.resolve().is_relative_to(bundle_resolved):
                    raise ScenarioRegistryError("Scenario manifest resolves outside its bundle directory")
                manifest = self._read_manifest(manifest_path)
                if bundle.name != manifest.id:
                    raise ScenarioRegistryError(
                        f"Scenario bundle directory {bundle.name!r} must match manifest ID {manifest.id!r}"
                    )
                existing = self._entries.get(manifest.id)
                if manifest.id in found:
                    raise ScenarioRegistryError(f"Duplicate scenario ID discovered: {manifest.id!r}")
                if existing is not None:
                    if existing.bundle_path == bundle.resolve():
                        continue
                    raise ScenarioRegistryError(f"Duplicate scenario ID discovered: {manifest.id!r}")
                found[manifest.id] = _ScenarioEntry(bundle.resolve(), manifest)
        self._entries.update(found)
        return tuple(sorted(found))

    @staticmethod
    def _read_manifest(path: Path) -> ScenarioManifest:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return ScenarioManifest.model_validate(raw)
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            raise ScenarioRegistryError(f"Invalid scenario manifest {path}: {exc}") from exc

    def register_bundle(self, bundle_path: str | Path, *, replace: bool = False) -> str:
        """Register one bundle directory, useful for user-provided scenario packs."""
        bundle = Path(bundle_path).expanduser().resolve()
        if not bundle.is_dir():
            raise ScenarioRegistryError(f"Scenario bundle directory does not exist: {bundle}")
        manifest_path = bundle / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise ScenarioRegistryError(f"Scenario bundle is missing {MANIFEST_FILENAME}")
        if not manifest_path.resolve().is_relative_to(bundle):
            raise ScenarioRegistryError("Scenario manifest resolves outside its bundle directory")
        manifest = self._read_manifest(manifest_path)
        if bundle.name != manifest.id:
            raise ScenarioRegistryError(
                f"Scenario bundle directory {bundle.name!r} must match manifest ID {manifest.id!r}"
            )
        if manifest.id in self._entries and not replace:
            raise ScenarioRegistryError(f"Scenario {manifest.id!r} is already registered")
        self._entries[manifest.id] = _ScenarioEntry(bundle, manifest)
        return manifest.id

    def unregister(self, scenario_id: str) -> None:
        self._entries.pop(scenario_id, None)

    def has(self, scenario_id: str) -> bool:
        return scenario_id in self._entries

    def manifest(self, scenario_id: str) -> ScenarioManifest:
        try:
            return self._entries[scenario_id].manifest
        except KeyError as exc:
            raise ScenarioRegistryError(f"Unknown scenario {scenario_id!r}") from exc

    def list_scenarios(self) -> list[ScenarioSummary]:
        return [
            ScenarioSummary(
                id=entry.manifest.id,
                version=entry.manifest.version,
                title=entry.manifest.title,
                category=entry.manifest.category,
                description=entry.manifest.description,
                tags=list(entry.manifest.tags),
                mechanic_ids=list(entry.manifest.mechanics),
                bundle_path=str(entry.bundle_path),
            )
            for _, entry in sorted(self._entries.items())
        ]

    def load(self, scenario_id: str) -> ScenarioDefinition:
        entry = self._entries.get(scenario_id)
        if entry is None:
            raise ScenarioRegistryError(f"Unknown scenario {scenario_id!r}")
        content_path = (entry.bundle_path / entry.manifest.content_file).resolve()
        if not content_path.is_relative_to(entry.bundle_path):
            raise ScenarioRegistryError("Scenario content file resolves outside its bundle directory")
        if not content_path.is_file():
            raise ScenarioRegistryError(f"Scenario content file does not exist: {content_path}")
        size = content_path.stat().st_size
        if size > MAX_SCENARIO_CONTENT_BYTES:
            raise ScenarioRegistryError(
                f"Scenario content file is too large ({size} bytes; limit {MAX_SCENARIO_CONTENT_BYTES})"
            )
        try:
            raw = json.loads(content_path.read_text(encoding="utf-8"))
            scenario = ScenarioDefinition.model_validate(raw)
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            raise ScenarioRegistryError(f"Invalid scenario content for {scenario_id!r}: {exc}") from exc

        manifest = entry.manifest
        if scenario.id != manifest.id:
            raise ScenarioRegistryError(
                f"Manifest ID {manifest.id!r} does not match content ID {scenario.id!r}"
            )
        if scenario.version != manifest.version:
            raise ScenarioRegistryError(
                f"Manifest version {manifest.version} does not match content version {scenario.version}"
            )
        if scenario.title != manifest.title:
            raise ScenarioRegistryError(
                f"Manifest title {manifest.title!r} does not match content title {scenario.title!r}"
            )
        if scenario.category != manifest.category:
            raise ScenarioRegistryError(
                f"Manifest category {manifest.category!r} does not match content category {scenario.category!r}"
            )
        if set(scenario.mechanics) != set(manifest.mechanics):
            raise ScenarioRegistryError(
                "Manifest mechanic list does not match scenario content: "
                f"manifest={sorted(manifest.mechanics)}, content={sorted(scenario.mechanics)}"
            )
        try:
            from .scenario_validation import validate_scenario_definition
            validation = validate_scenario_definition(scenario, mechanic_registry=self.mechanic_registry)
            if not validation.valid:
                details = "; ".join(item.message for item in validation.findings if item.severity == "error")
                raise ValueError(details or "Scenario failed pre-launch validation")
        except Exception as exc:
            raise ScenarioRegistryError(f"Scenario pre-launch validation failed: {exc}") from exc
        return scenario

    def load_simulation_policies(self, scenario_id: str):
        """Load optional deterministic test policies declared by the manifest."""
        entry = self._entries.get(scenario_id)
        if entry is None:
            raise ScenarioRegistryError(f"Unknown scenario {scenario_id!r}")
        filename = entry.manifest.simulation_policies_file
        if filename is None:
            return None
        path = (entry.bundle_path / filename).resolve()
        if not path.is_relative_to(entry.bundle_path) or not path.is_file():
            raise ScenarioRegistryError("Simulation policy file is missing or resolves outside its scenario bundle")
        try:
            from .scenario_testing import (
                ScenarioSimulationPolicySet, validate_simulation_policy_references,
            )
            policy_set = ScenarioSimulationPolicySet.from_file(path)
            scenario = self.load(scenario_id)
            validate_simulation_policy_references(scenario, policy_set)
            return policy_set
        except Exception as exc:
            raise ScenarioRegistryError(f"Invalid simulation policies for {scenario_id!r}: {exc}") from exc

    def validate(self, scenario_id: str) -> dict[str, object]:
        """Load a bundle and run static plus runtime contract validation."""
        scenario = self.load(scenario_id)
        from .scenario_testing import run_scenario_validation_and_contracts
        report = run_scenario_validation_and_contracts(scenario, mechanic_registry=self.mechanic_registry)
        if self.manifest(scenario_id).simulation_policies_file:
            try:
                policies = self.load_simulation_policies(scenario_id)
                report["simulation_policies"] = {"valid": True, "count": len(policies.policies) if policies else 0}
            except Exception as exc:
                report["simulation_policies"] = {"valid": False, "error": str(exc)}
                report["passed"] = False
        return report

    def clone(self) -> "ScenarioRegistry":
        clone = ScenarioRegistry(roots=[], mechanic_registry=self.mechanic_registry.clone(), discover=False)
        clone._entries = dict(self._entries)
        return clone


DEFAULT_SCENARIO_REGISTRY = ScenarioRegistry()
DEFAULT_SCENARIO_ID = "sinking_cruise_ship"
