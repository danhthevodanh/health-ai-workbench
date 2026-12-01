# Health AI Workbench

Two portfolio-grade Python services for healthcare operations:

- **Medical document / license extractor**: accepts a PDF, image, or OCR text and returns validated, structured JSON for pharmacy licenses, registration certificates, and invoices.
- **Intelligent product matcher**: resolves messy supplier product descriptions to a clean healthcare catalog, with ranked candidates and scores.

The repository deliberately uses **synthetic data only**. It runs locally using rule-based extraction and lexical ranking, with optional OCR, strict OpenAI structured output, and SentenceTransformer semantic matching.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,demo]"
uvicorn health_ai.api:app --app-dir src --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API, or in a second terminal run:

```bash
streamlit run streamlit_app.py
```

## API examples

Extract from existing OCR text (useful for integrations where OCR is separate):

```bash
curl -X POST http://127.0.0.1:8000/v1/documents/extract-text \
  -H 'content-type: application/json' \
  -d '{"ocr_text":"PHARMACY LICENSE\nLicensee: Blue River Pharmacy\nLicense Number: PH-2025-001\nIssue Date: 2025-01-10\nExpiry Date: 2027-01-09\nAddress: 10 River Road"}'
```

Upload a document or match products:

```bash
curl -F file=@document.pdf http://127.0.0.1:8000/v1/documents/extract
curl -X POST http://127.0.0.1:8000/v1/products/match -H 'content-type: application/json' -d '{"query":"para 500mg tabs 100","top_k":3}'
```

For folder or supplier feeds, `POST /v1/products/match-csv` accepts a CSV with a `query` column and returns CSV with the best catalog match.

## Extraction design

`/v1/documents/extract` routes text PDFs through `pypdf`; images and scanned PDFs can use Tesseract by installing the system binary plus `pip install -e '.[ocr]'`. `/v1/documents/extract-text` is an intentionally testable OCR hand-off.

All output is constrained by Pydantic models. The default `rules` backend is deterministic for local development. Set `EXTRACTION_BACKEND=openai` and `OPENAI_API_KEY` to use the OpenAI Chat Completions JSON-schema response format (`strict: true`), while retaining the same Pydantic validation at the boundary.

The response includes per-field confidence, an explicit `uncertain_fields` list, and validation messages for missing document-specific fields, invalid date order, and expiry. A low confidence score means “needs human review,” not “incorrect.”

## Product matching design

The default hybrid-ready matcher uses normalized token cosine similarity: transparent, dependency-light, and easy to diagnose. Set `MATCHING_BACKEND=semantic` after `pip install -e '.[semantic]'` to switch to local SentenceTransformer embeddings; ranking remains API-compatible. In production, combine dense retrieval with field-aware filters (strength/form), synonyms, and a review queue for low-score matches.

## Evaluation

The included evaluation assets are 12 synthetic document OCR transcripts and 12 synthetic supplier-name-to-SKU cases:

```bash
PYTHONPATH=src python scripts/evaluate.py
```

Metrics include document field-level accuracy, product `precision@1`, `recall@3`, and p50 latency. Treat these as regression-test fixtures rather than a claim about real-world performance. Before deployment, create a consented, de-identified test set stratified by document country, scan quality, language, layout, and supplier conventions.

Known failure cases: severely skewed scans, handwritten fields, tabular line items, multiple products sharing a name but differing in strength, OCR digit/letter swaps, and unfamiliar abbreviations. These should route to manual review, not automatic approval.

## Responsible AI and privacy

- Never send patient identifiers, prescriptions, payment details, national IDs, or unredacted commercial documents to an external model without an approved data-processing agreement and explicit governance.
- Store only the minimum audit metadata necessary; use encryption, short retention, access controls, and deletion workflows for uploads.
- Keep human approval for license eligibility, product substitution, and any workflow with regulatory impact.
- This demo contains no real healthcare records or licenses and is not a clinical or compliance decision system.

## Project layout

```text
src/health_ai/            FastAPI application and domain modules
data/catalog/             Synthetic clean catalog
data/evaluation/          Synthetic evaluation fixtures
scripts/evaluate.py       Repeatable accuracy/latency measurement
streamlit_app.py          Optional demo interface
tests/                    Focused unit tests
```
