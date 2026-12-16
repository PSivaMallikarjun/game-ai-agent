from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config=SettingsConfigDict(env_file=".env",env_prefix="GAMEAI_",extra="ignore")
    database_path: str="./data/training.sqlite3"
    model_path: str="./models/q-policy.json"
    api_key: str|None=None
    cors_origins: str="http://localhost:5173"
    max_episodes: int=10000
    max_board_size: int=24


@lru_cache
def get_settings()->Settings: return Settings()
