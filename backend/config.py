# ============================================================
# config.py - Central configuration for Resume-to-DEET System
# ============================================================

import os
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment or .env file."""

    # --- App ---
    APP_NAME: str = "Resume-to-DEET Registration System"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # --- Database ---
    DATABASE_URL: str = "sqlite:///./resume_deet.db"

    # --- File Upload ---
    UPLOAD_DIR: Path = Path("data/uploads")
    MAX_FILE_SIZE_MB: int = 10
    ALLOWED_EXTENSIONS: list = [".pdf", ".docx", ".doc", ".png", ".jpg", ".jpeg", ".tiff"]

    # --- NLP ---
    SPACY_MODEL: str = "en_core_web_lg"
    CONFIDENCE_THRESHOLD: float = 0.75  # Below this → flag for manual review
    SIMILARITY_THRESHOLD: float = 0.85  # Duplicate detection threshold

    # --- OCR ---
    TESSERACT_LANG: str = "eng"
    OCR_DPI: int = 300

    # --- Transformers ---
    NER_MODEL: str = "dslim/bert-base-NER"   # HuggingFace NER model
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"  # Sentence transformer

    # --- DEET API ---
    DEET_API_ENDPOINT: str = "http://localhost:8000/api/v1/deet/submit"
    DEET_API_KEY: str = "demo-key-replace-in-production"

    # --- Logging ---
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "logs/app.log"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Singleton settings instance
settings = Settings()

# Ensure required directories exist
settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
Path("logs").mkdir(exist_ok=True)
Path("data/outputs").mkdir(parents=True, exist_ok=True)
