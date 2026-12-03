"""Package-friendly Alembic CLI for source and wheel installations."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from alembic import command
from alembic.config import Config

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # pragma: no cover - optional until web extras are installed
    pass


def make_config() -> Config:
    config = Config()
    migration_dir = Path(__file__).with_name("migrations").resolve()
    config.set_main_option("script_location", str(migration_dir).replace("%", "%%"))
    config.set_main_option(
        "sqlalchemy.url",
        os.getenv("SURVIVE_SOMEHOW_DATABASE_URL", "sqlite:///./survive_somehow.db").replace("%", "%%"),
    )
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Survive, Somehow database migrations")
    subparsers = parser.add_subparsers(dest="operation", required=True)
    upgrade = subparsers.add_parser("upgrade", help="Apply migrations")
    upgrade.add_argument("revision", nargs="?", default="head")
    downgrade = subparsers.add_parser("downgrade", help="Roll back migrations")
    downgrade.add_argument("revision", nargs="?", default="-1")
    subparsers.add_parser("current", help="Show current database revision")
    subparsers.add_parser("history", help="Show migration history")
    args = parser.parse_args()
    config = make_config()

    if args.operation == "upgrade":
        command.upgrade(config, args.revision)
    elif args.operation == "downgrade":
        command.downgrade(config, args.revision)
    elif args.operation == "current":
        command.current(config, verbose=True)
    elif args.operation == "history":
        command.history(config, verbose=True)


if __name__ == "__main__":
    main()
