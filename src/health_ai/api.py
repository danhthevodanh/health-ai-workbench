import csv
from io import StringIO
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse

from health_ai.document_extractor import ExtractionResult, TextExtractionRequest, get_extractor
from health_ai.document_extractor.ocr import OcrUnavailableError, extract_text
from health_ai.product_matcher import BatchMatchRequest, MatchRequest, ProductMatch, ProductMatcher

app = FastAPI(
    title="Health AI Workbench",
    version="0.1.0",
    description="Privacy-conscious document extraction and healthcare product matching.",
)
matcher = ProductMatcher()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/documents/extract-text", response_model=ExtractionResult)
def extract_document_text(payload: TextExtractionRequest) -> ExtractionResult:
    try:
        return get_extractor().extract(payload.ocr_text, payload.document_hint)
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/v1/documents/extract", response_model=ExtractionResult)
async def extract_document(file: Annotated[UploadFile, File()]) -> ExtractionResult:
    if not file.filename:
        raise HTTPException(status_code=422, detail="A filename is required.")
    try:
        text = extract_text(await file.read(), file.filename)
        if not text:
            raise HTTPException(status_code=422, detail="No readable text found in upload.")
        return get_extractor().extract(text)
    except OcrUnavailableError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/v1/products/match", response_model=list[ProductMatch])
def match_product(payload: MatchRequest) -> list[ProductMatch]:
    return matcher.match(payload.query, payload.top_k)


@app.post("/v1/products/match-batch", response_model=list[list[ProductMatch]])
def match_products(payload: BatchMatchRequest) -> list[list[ProductMatch]]:
    return [matcher.match(query, payload.top_k) for query in payload.queries]


@app.post("/v1/products/match-csv", response_class=PlainTextResponse)
async def match_products_csv(file: Annotated[UploadFile, File()], top_k: int = 1) -> str:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=422, detail="Upload a CSV containing a query column.")
    rows = list(csv.DictReader(StringIO((await file.read()).decode("utf-8"))))
    if not rows or "query" not in rows[0]:
        raise HTTPException(status_code=422, detail="CSV must have a query column.")
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=["query", "best_sku", "best_name", "score"])
    writer.writeheader()
    for row in rows:
        best_match = matcher.match(row["query"], top_k)[0]
        writer.writerow(
            {
                "query": row["query"],
                "best_sku": best_match.product.sku,
                "best_name": best_match.product.name,
                "score": best_match.score,
            }
        )
    return output.getvalue()
