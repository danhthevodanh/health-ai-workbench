from io import BytesIO
from pathlib import Path


class OcrUnavailableError(RuntimeError):
    pass


def extract_text(payload: bytes, filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".csv"}:
        return payload.decode("utf-8", errors="replace")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as error:
            raise OcrUnavailableError("Install pypdf to read PDF files.") from error
        reader = PdfReader(BytesIO(payload))
        text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
        if text:
            return text
        raise OcrUnavailableError("This PDF has no text layer; install Tesseract for scanned PDFs.")
    try:
        import pytesseract
        from PIL import Image
    except ImportError as error:
        raise OcrUnavailableError(
            "Image OCR needs Pillow, pytesseract, and the Tesseract system binary. "
            "Alternatively send extracted text to /v1/documents/extract-text."
        ) from error
    try:
        return pytesseract.image_to_string(Image.open(BytesIO(payload))).strip()
    except Exception as error:
        raise OcrUnavailableError(f"Could not OCR {filename}: {error}") from error
