from pathlib import Path
from pydantic_settings import BaseSettings

ROOT_DIR = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):
    APP_NAME: str = "SignGuard AI"
    DEBUG: bool = True
    DATABASE_URL: str = f"sqlite:///{ROOT_DIR / 'signguard.db'}"

    class Config:
        env_file = ROOT_DIR / ".env"

settings = Settings()