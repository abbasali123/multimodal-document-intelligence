from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: SecretStr = SecretStr("")
    vlm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    demo_mode: bool = False

    auto_approve_min: float = 0.90
    unreadable_ocr_min: float = 0.45
    audit_sample_rate: float = 0.05
    totals_tolerance: float = 0.02

    pii_types: str = "email,phone,iban,credit_card,ssn,date_of_birth,person_name,id_number"
    pii_before_llm: bool = True
    serve_originals: bool = False
    retention_days: int = 30
    max_upload_mb: int = 15
    max_pages: int = 10

    data_dir: str = "data"
    api_key: str = ""
    cors_origins: str = "http://localhost:5173,http://localhost:3000"
    log_level: str = "INFO"

    @property
    def use_real_models(self) -> bool:
        return bool(self.openai_api_key.get_secret_value()) and not self.demo_mode

    @property
    def pii_type_set(self) -> set[str]:
        return {t.strip() for t in self.pii_types.split(",") if t.strip()}

    @property
    def origins(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
