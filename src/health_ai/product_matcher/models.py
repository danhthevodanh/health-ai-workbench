from pydantic import BaseModel, Field


class CatalogProduct(BaseModel):
    sku: str
    name: str
    description: str
    brand: str | None = None
    strength: str | None = None
    form: str | None = None


class ProductMatch(BaseModel):
    product: CatalogProduct
    score: float = Field(ge=0, le=1)
    lexical_score: float = Field(ge=0, le=1)
    semantic_score: float | None = Field(default=None, ge=0, le=1)
    matched_terms: list[str]


class MatchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1_000)
    top_k: int = Field(default=5, ge=1, le=20)


class BatchMatchRequest(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=20)
