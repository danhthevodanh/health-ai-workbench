from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class DocumentType(StrEnum):
    pharmacy_license = "pharmacy_license"
    product_registration_certificate = "product_registration_certificate"
    invoice = "invoice"
    unknown = "unknown"


class DocumentFields(BaseModel):
    name: str | None = None
    license_or_registration_number: str | None = None
    issue_date: str | None = None
    expiry_date: str | None = None
    address: str | None = None
    product_codes: list[str] = Field(default_factory=list)
    invoice_number: str | None = None

    @field_validator("issue_date", "expiry_date")
    @classmethod
    def require_iso_dates(cls, value: str | None) -> str | None:
        if value is None:
            return None
        datetime.strptime(value, "%Y-%m-%d")
        return value


class ExtractionResult(BaseModel):
    document_type: DocumentType
    fields: DocumentFields
    field_confidence: dict[str, float]
    uncertain_fields: list[str] = Field(default_factory=list)
    validation_issues: list[str] = Field(default_factory=list)
    source: str
    latency_ms: float


class TextExtractionRequest(BaseModel):
    ocr_text: str = Field(min_length=3, max_length=50_000)
    document_hint: DocumentType | None = None
