import json
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol
from urllib import error, request

from health_ai.settings import settings

from .models import DocumentFields, DocumentType, ExtractionResult
from .validation import validate_fields

DATE_PATTERNS = (
    r"(?P<year>20\d{2})[-/.](?P<month>0?[1-9]|1[0-2])[-/.](?P<day>0?[1-9]|[12]\d|3[01])(?!\d)",
    r"(?P<day>0?[1-9]|[12]\d|3[01])[-/.](?P<month>0?[1-9]|1[0-2])[-/.](?P<year>20\d{2})(?!\d)",
)


def _normalise_date(value: str) -> str | None:
    for pattern in DATE_PATTERNS:
        match = re.search(pattern, value)
        if match:
            pieces = match.groupdict()
            try:
                return datetime(
                    int(pieces["year"]), int(pieces["month"]), int(pieces["day"])
                ).strftime("%Y-%m-%d")
            except ValueError:
                return None
    return None


def _capture(text: str, labels: tuple[str, ...]) -> str | None:
    for label in labels:
        match = re.search(rf"(?im)^\s*{label}\s*[:#-]\s*(.+?)\s*$", text)
        if match:
            return match.group(1).strip(" .")
    return None


def _document_type(text: str, hint: DocumentType | None) -> DocumentType:
    if hint:
        return hint
    lowered = text.lower()
    if "invoice" in lowered or "bill to" in lowered:
        return DocumentType.invoice
    if "registration certificate" in lowered or "product registration" in lowered:
        return DocumentType.product_registration_certificate
    if "pharmacy" in lowered or "dispensing" in lowered or "license" in lowered:
        return DocumentType.pharmacy_license
    return DocumentType.unknown


def _confidence(value: object) -> float:
    if value is None or value == []:
        return 0.0
    return 0.74


class Extractor(Protocol):
    def extract(self, text: str, hint: DocumentType | None = None) -> ExtractionResult: ...


@dataclass
class RuleBasedExtractor:
    source: str = "rules"

    def extract(self, text: str, hint: DocumentType | None = None) -> ExtractionResult:
        started = time.perf_counter()
        document_type = _document_type(text, hint)
        dates = [_normalise_date(line) for line in text.splitlines()]
        dates = [item for item in dates if item]
        product_codes = re.findall(
            r"(?im)\b(?:SKU|CODE|PRODUCT\s*CODE)\s*[:#-]?\s*([A-Z0-9-]{4,})",
            text,
        )
        fields = DocumentFields(
            name=_capture(
                text,
                ("licensee", "company", "business name", "supplier", "customer", "name"),
            ),
            license_or_registration_number=_capture(
                text,
                (
                    "license number",
                    "licence number",
                    "registration number",
                    "certificate number",
                    "reg no",
                ),
            ),
            issue_date=_normalise_date(
                _capture(text, ("issue date", "issued on", "date issued")) or ""
            ) or (dates[0] if dates else None),
            expiry_date=_normalise_date(
                _capture(text, ("expiry date", "expiration date", "valid until", "expires")) or ""
            ) or (dates[1] if len(dates) > 1 else None),
            address=_capture(text, ("address", "registered address", "premises")),
            product_codes=list(dict.fromkeys(product_codes)),
            invoice_number=_capture(text, ("invoice number", "invoice no", "invoice #")),
        )
        confidence = {
            field_name: _confidence(getattr(fields, field_name))
            for field_name in DocumentFields.model_fields
        }
        uncertain = [field for field, score in confidence.items() if score < 0.7]
        return ExtractionResult(
            document_type=document_type,
            fields=fields,
            field_confidence=confidence,
            uncertain_fields=uncertain,
            validation_issues=validate_fields(document_type, fields),
            source=self.source,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )


@dataclass
class OpenAIStructuredExtractor:
    api_key: str
    model: str
    source: str = "openai_strict_json"

    def extract(self, text: str, hint: DocumentType | None = None) -> ExtractionResult:
        started = time.perf_counter()
        schema = DocumentFields.model_json_schema()
        instruction = (
            "Extract healthcare business-document fields from OCR text. Return only JSON matching "
            "the supplied schema. Dates must be YYYY-MM-DD; unknown values must be null or []. "
            f"Document type hint: {hint.value if hint else 'none'}. OCR text:\n{text}"
        )
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": instruction}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "document_fields", "strict": True, "schema": schema},
            },
            "temperature": 0,
        }
        http_request = request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(http_request, timeout=30) as response:
                payload = json.load(response)
        except error.HTTPError as exc:
            raise RuntimeError(f"OpenAI extraction failed with HTTP {exc.code}.") from exc
        fields = DocumentFields.model_validate_json(payload["choices"][0]["message"]["content"])
        document_type = _document_type(text, hint)
        confidence = {
            field_name: 0.9 if getattr(fields, field_name) not in (None, []) else 0.0
            for field_name in DocumentFields.model_fields
        }
        return ExtractionResult(
            document_type=document_type,
            fields=fields,
            field_confidence=confidence,
            uncertain_fields=[field for field, score in confidence.items() if score < 0.7],
            validation_issues=validate_fields(document_type, fields),
            source=self.source,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )


def get_extractor() -> Extractor:
    if settings.extraction_backend.lower() == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("EXTRACTION_BACKEND=openai requires OPENAI_API_KEY.")
        return OpenAIStructuredExtractor(settings.openai_api_key, settings.openai_model)
    return RuleBasedExtractor()
