import os
import urllib.parse
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    PROJECT_NAME: str = "GovAI Hub Enterprise API"
    API_V1_STR: str = "/api/v1"
    ADMIN_SECRET: str = os.getenv("ADMIN_SECRET", "GOVAI_ADMIN_SECRET_CHANGE_ME")

    # MySQL Database
    MYSQL_USER: str = os.getenv("MYSQL_USER", "govai")
    MYSQL_PASSWORD: str = os.getenv("MYSQL_PASSWORD", "govai_password_secure")
    MYSQL_HOST: str = os.getenv("MYSQL_HOST", "localhost")
    MYSQL_PORT: str = os.getenv("MYSQL_PORT", "3306")
    MYSQL_DB: str = os.getenv("MYSQL_DB", "govai_db")
    LLM_MYSQL_DB: str = os.getenv("LLM_MYSQL_DB", "govai_llm_analytics_db")
    LLM_ANALYTICS_DATABASE_URL: str = os.getenv("LLM_ANALYTICS_DATABASE_URL", "")
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "grq_asdasd")

    # Computed Async MySQL URI
    @property
    def DATABASE_URL(self) -> str:
        # Encode the password to handle special characters like '@'
        encoded_password = urllib.parse.quote_plus(self.MYSQL_PASSWORD)
        return f"mysql+aiomysql://{self.MYSQL_USER}:{encoded_password}@{self.MYSQL_HOST}:{self.MYSQL_PORT}/{self.MYSQL_DB}"

    @property
    def RESOLVED_LLM_ANALYTICS_DATABASE_URL(self) -> str:
        if self.LLM_ANALYTICS_DATABASE_URL:
            return self.LLM_ANALYTICS_DATABASE_URL
        encoded_password = urllib.parse.quote_plus(self.MYSQL_PASSWORD)
        return f"mysql+aiomysql://{self.MYSQL_USER}:{encoded_password}@{self.MYSQL_HOST}:{self.MYSQL_PORT}/{self.LLM_MYSQL_DB}"

    # Kafka & Qdrant
    KAFKA_BROKER_URL: str = os.getenv("KAFKA_BROKER_URL", "localhost:9092")
    QDRANT_HOST: str = os.getenv("QDRANT_HOST", "localhost")
    QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", 6333))

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
