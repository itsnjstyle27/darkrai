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
    DEBUG: bool = False
    API_V1_STR: str = "/api/v1"

    # API security. With DARKRAI_API_KEY set, every /api/v1 route requires the
    # key in the X-API-Key header (WebSockets: ?api_key=...).
    DARKRAI_API_KEY: Optional[str] = None
    DARKRAI_CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"
    DARKRAI_RATE_LIMIT_PER_MINUTE: int = 30

    # Database
    POSTGRES_SERVER: str = "localhost"
    POSTGRES_USER: str = "darkrai"
    POSTGRES_PASSWORD: str = "darkrai_password"
    POSTGRES_DB: str = "darkrai_db"
    DATABASE_URL: Optional[str] = None

    # pgvector DB
    VECTOR_DB_SERVER: str = "localhost"
    VECTOR_DB_PORT: int = 5433
    VECTOR_DB_USER: str = "darkrai_vector"
    VECTOR_DB_PASSWORD: str = "darkrai_vector_password"
    VECTOR_DB_NAME: str = "darkrai_vector_db"
    VECTOR_DATABASE_URL: Optional[str] = None

    # ML model names
    GOAL_MODEL_NAME: str = "google/flan-t5-small"
    PLANNER_MODEL_NAME: str = "google/flan-t5-small"
    EVALUATOR_MODEL_NAME: str = "google/flan-t5-small"
    TOOL_SELECTOR_MODEL: str = "all-MiniLM-L6-v2"

    @property
    def cors_origins(self) -> List[str]:
        return [origin.strip() for origin in self.DARKRAI_CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def database_url(self) -> str:
        return f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_SERVER}/{self.POSTGRES_DB}"

    @property
    def vector_db_url(self) -> str:
        return (
            f"postgresql://{self.VECTOR_DB_USER}:{self.VECTOR_DB_PASSWORD}"
            f"@{self.VECTOR_DB_SERVER}:{self.VECTOR_DB_PORT}/{self.VECTOR_DB_NAME}"
        )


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
