from typing import List, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Process configuration, read from the environment or a local ``.env`` file.

    Component switches that are read where the component is built (LLM
    provider, policy, permissions, model checkpoints) are documented in
    ``backend/agent/runtime/services.py`` and ``.env.example``.
    """

    model_config = SettingsConfigDict(env_file=".env", case_sensitive=True, extra="ignore")

    PROJECT_NAME: str = "Darkrai"
    VERSION: str = "0.2.0"
    API_V1_STR: str = "/api/v1"

    # API security. With DARKRAI_API_KEY set, every /api/v1 route requires the
    # key in the X-API-Key header (WebSockets: ?api_key=...).
    DARKRAI_API_KEY: Optional[str] = None
    DARKRAI_CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"
    DARKRAI_RATE_LIMIT_PER_MINUTE: int = 30

    # Database
    DATABASE_URL: Optional[str] = None
    VECTOR_DATABASE_URL: Optional[str] = None  # pgvector; unset means local JSON memory

    @property
    def cors_origins(self) -> List[str]:
        return [origin.strip() for origin in self.DARKRAI_CORS_ORIGINS.split(",") if origin.strip()]


settings = Settings()


def sqlalchemy_url(url: str) -> str:
    """Name the PostgreSQL driver explicitly: psycopg2, the one requirements.txt installs.

    SQLAlchemy 2.1 changed the driver a bare ``postgresql://`` URL selects from
    psycopg2 to psycopg 3, which broke the Docker image while local installs
    (SQLAlchemy 2.0) kept working. URLs that name a driver, and other databases,
    pass through unchanged.
    """
    for scheme in ("postgresql://", "postgres://"):
        if url.startswith(scheme):
            return "postgresql+psycopg2://" + url[len(scheme) :]
    return url
