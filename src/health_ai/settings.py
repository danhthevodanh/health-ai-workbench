from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    extraction_backend: str = os.getenv("EXTRACTION_BACKEND", "rules")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    matching_backend: str = os.getenv("MATCHING_BACKEND", "lexical")
    sentence_transformer_model: str = os.getenv(
        "SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2"
    )


settings = Settings()
