from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=True, extra="ignore")

    PROJECT_NAME: str = "Darkrai"
    DEBUG: bool = True
    API_V1_STR: str = "/api/v1"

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
    def database_url(self) -> str:
        return f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_SERVER}/{self.POSTGRES_DB}"

    @property
    def vector_db_url(self) -> str:
        return (
            f"postgresql://{self.VECTOR_DB_USER}:{self.VECTOR_DB_PASSWORD}"
            f"@{self.VECTOR_DB_SERVER}:{self.VECTOR_DB_PORT}/{self.VECTOR_DB_NAME}"
        )


settings = Settings()
