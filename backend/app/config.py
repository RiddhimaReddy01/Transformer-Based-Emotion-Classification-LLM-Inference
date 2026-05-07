"""Application configuration loaded from environment variables."""

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with type-safe environment variable loading."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Groq API Configuration
    groq_api_key: str
    """Groq API key for LLM inference."""

    # Application Configuration
    debug: bool = False
    log_level: str = "INFO"

    # Database Configuration
    database_url: str = "sqlite:///data/trace_logs.db"
    faiss_db_path: str = "./data/faiss_db"

    # Model Configuration
    emotion_model_name: str = "j-hartmann/emotion-english-distilroberta-base"
    safety_model_path: str = "../outputs_partB_lm"
    sentence_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # LLM Router Configuration
    low_risk_model: str = "llama3-8b-8192"
    high_risk_model: str = "llama-3.1-70b-versatile"

    # Timeout Configuration (milliseconds)
    emotion_timeout_ms: int = 5000
    memory_timeout_ms: int = 2000
    llm_timeout_ms: int = 30000
    total_timeout_ms: int = 45000

    @field_validator("debug", mode="before")
    @classmethod
    def normalize_debug(cls, value):
        """Accept deployment-style DEBUG values in addition to booleans."""
        if isinstance(value, str) and value.lower() in {"release", "prod", "production"}:
            return False
        return value


def get_settings() -> Settings:
    """Load and return application settings from environment."""
    return Settings()
