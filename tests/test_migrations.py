"""Alembic migrations must build the full schema and stay in sync with the models."""

from pathlib import Path

from alembic import command
from alembic.config import Config

ROOT = Path(__file__).resolve().parents[1]


def test_migrations_upgrade_and_match_models(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'migrated.db').as_posix()}")
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "backend" / "database" / "migrations"))
    command.upgrade(config, "head")
    command.check(config)  # raises if the models changed without a new revision
    command.downgrade(config, "base")


def test_postgres_urls_name_the_installed_driver():
    """SQLAlchemy 2.1 maps a bare postgresql:// URL to psycopg 3, which is not installed (broke Docker)."""
    from backend.config.settings import sqlalchemy_url

    assert sqlalchemy_url("postgresql://u:p@db:5432/x") == "postgresql+psycopg2://u:p@db:5432/x"
    assert sqlalchemy_url("postgres://u:p@db/x") == "postgresql+psycopg2://u:p@db/x"
    assert sqlalchemy_url("postgresql+psycopg://u:p@db/x") == "postgresql+psycopg://u:p@db/x"
    assert sqlalchemy_url("sqlite:///x.db") == "sqlite:///x.db"
