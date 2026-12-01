from datetime import date, datetime

from .models import DocumentFields, DocumentType


REQUIRED_FIELDS: dict[DocumentType, tuple[str, ...]] = {
    DocumentType.pharmacy_license: ("name", "license_or_registration_number", "address"),
    DocumentType.product_registration_certificate: (
        "name",
        "license_or_registration_number",
    ),
    DocumentType.invoice: ("name", "invoice_number"),
    DocumentType.unknown: (),
}


def validate_fields(document_type: DocumentType, fields: DocumentFields) -> list[str]:
    issues = [
        f"Missing required field: {field_name}"
        for field_name in REQUIRED_FIELDS[document_type]
        if not getattr(fields, field_name)
    ]
    if fields.issue_date and fields.expiry_date and fields.issue_date > fields.expiry_date:
        issues.append("Issue date must be on or before expiry date.")
    if fields.expiry_date:
        expiry = datetime.strptime(fields.expiry_date, "%Y-%m-%d").date()
        if expiry < date.today():
            issues.append("Document is expired.")
    return issues
