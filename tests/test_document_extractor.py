from health_ai.document_extractor.extractor import RuleBasedExtractor
from health_ai.document_extractor.models import DocumentType


def test_extracts_and_normalises_pharmacy_license() -> None:
    result = RuleBasedExtractor().extract(
        "PHARMACY LICENSE\nLicensee: Blue River Pharmacy\nLicense Number: PH-2025-001\n"
        "Issue Date: 15/02/2025\nExpiry Date: 14/02/2027\nAddress: 10 River Road, Hanoi"
    )

    assert result.document_type == DocumentType.pharmacy_license
    assert result.fields.license_or_registration_number == "PH-2025-001"
    assert result.fields.issue_date == "2025-02-15"
    assert result.fields.expiry_date == "2027-02-14"
    assert result.fields.address == "10 River Road, Hanoi"


def test_flags_missing_required_fields() -> None:
    result = RuleBasedExtractor().extract("PHARMACY LICENSE\nLicense Number: PH-2025-001")

    assert "name" in result.uncertain_fields
    assert any("Missing required field: name" in issue for issue in result.validation_issues)
