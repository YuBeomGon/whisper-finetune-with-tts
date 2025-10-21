import os
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None


def _candidate_env_paths() -> list[Path]:
    """
    Return candidate .env paths in priority order.

    1) conf/.env.<APP_ENV> at repo root
    2) tts-pipe/conf/.env.<APP_ENV>
    3) conf/.env at repo root
    4) tts-pipe/conf/.env
    """
    app_env = os.getenv("APP_ENV", "dev").strip()
    here = Path(__file__).resolve()
    repo_root = here.parents[3]
    tts_root = here.parents[2]
    return [
        repo_root / "conf" / f".env.{app_env}",
        tts_root / "conf" / f".env.{app_env}",
        repo_root / "conf" / ".env",
        tts_root / "conf" / ".env",
    ]


def _load_dotenv_if_available() -> Optional[Path]:
    if load_dotenv is None:
        return None
    for path in _candidate_env_paths():
        if path.exists():
            load_dotenv(dotenv_path=path)
            return path
    return None


class Settings:
    """
    Centralized settings loaded from environment variables.
    """

    def __init__(self):
        # Core services
        self.DATABASE_URL: str = os.getenv("DATABASE_URL", "")
        self.MINIO_ENDPOINT_URL: str = os.getenv("MINIO_ENDPOINT_URL", "")
        self.MINIO_ACCESS_KEY: str = os.getenv("MINIO_ACCESS_KEY", "")
        self.MINIO_SECRET_KEY: str = os.getenv("MINIO_SECRET_KEY", "")
        self.MINIO_BUCKET_NAME: str = os.getenv("MINIO_BUCKET_NAME", "asr-lake")
        self.MINIO_BUCKET_TRAIN: str = os.getenv("MINIO_BUCKET_TRAIN", self.MINIO_BUCKET_NAME)

        # LLM / STT engines
        self.VLLM_API_URL: str = os.getenv("VLLM_API_URL", "http://127.0.0.1:27150/v1/chat/completions")
        self.VLLM_MODEL_NAME: str = os.getenv("VLLM_MODEL_NAME", "meta-llama/Llama-3.3-70B-Instruct")
        self.WHISPER_MODEL: str = os.getenv("WHISPER_MODEL", "deepdml/faster-whisper-large-v3-turbo-ct2")

        # Pipeline defaults
        self.OUTPUT_PREFIX: str = os.getenv("OUTPUT_PREFIX", "aig")
        self.OUTPUT_TZ: str = os.getenv("OUTPUT_TZ", "Asia/Seoul")
        self.CER_THRESHOLD: float = float(os.getenv("CER_THRESHOLD", "0.10"))
        self.MAX_RETRIES: int = int(os.getenv("MAX_RETRIES", "3"))
        self.BATCH_SIZE: int = int(os.getenv("BATCH", "256"))
        self.USE_TMP_FILES: bool = os.getenv("USE_TMP_FILES", "0") == "1"

    def validate(self) -> None:
        missing: list[str] = []
        for key in [
            "DATABASE_URL",
            "MINIO_ENDPOINT_URL",
            "MINIO_ACCESS_KEY",
            "MINIO_SECRET_KEY",
        ]:
            if not getattr(self, key):
                missing.append(key)
        if missing:
            raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")


_CACHED_SETTINGS: Optional[Settings] = None


def load_settings(validate: bool = True) -> Settings:
    global _CACHED_SETTINGS
    if _CACHED_SETTINGS is None:
        loaded = _load_dotenv_if_available()
        if loaded is not None:
            os.environ.setdefault("DOTENV_PATH", str(loaded))
        _CACHED_SETTINGS = Settings()
        if validate:
            _CACHED_SETTINGS.validate()
    return _CACHED_SETTINGS


