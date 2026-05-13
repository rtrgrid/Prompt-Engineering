from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data' / 'generated'
ARTIFACTS_DIR = BASE_DIR / 'artifacts'
DATA_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class Settings:
    google_cloud_project: str = os.getenv('GOOGLE_CLOUD_PROJECT', '')
    google_cloud_location: str = os.getenv('GOOGLE_CLOUD_LOCATION', 'global')
    google_genai_use_vertexai: bool = os.getenv('GOOGLE_GENAI_USE_VERTEXAI', 'True').lower() == 'true'
    gemini_model: str = os.getenv('GEMINI_MODEL', 'gemini-1.5-flash')
    langfuse_public_key: str = os.getenv('LANGFUSE_PUBLIC_KEY', '')
    langfuse_secret_key: str = os.getenv('LANGFUSE_SECRET_KEY', '')
    langfuse_host: str = os.getenv('LANGFUSE_HOST', '')
    postgres_user: str = os.getenv('POSTGRES_USER', 'postgres')
    postgres_password: str = os.getenv('POSTGRES_PASSWORD', 'postgres')
    postgres_db: str = os.getenv('POSTGRES_DB', 'synthetic_ai')
    postgres_host: str = os.getenv('POSTGRES_HOST', 'localhost')
    postgres_port: int = int(os.getenv('POSTGRES_PORT', '5432'))

    @property
    def sqlalchemy_url(self) -> str:
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


settings = Settings()
