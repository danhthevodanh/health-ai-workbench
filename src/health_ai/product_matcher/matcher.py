import csv
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from health_ai.settings import settings

from .models import CatalogProduct, ProductMatch

STOP_WORDS = {"and", "the", "for", "with", "of", "to", "mg", "ml", "tab", "tablet"}
ALIASES = {
    "acetaminophen": "paracetamol",
    "amoxycillin": "amoxicillin",
    "azithro": "azithromycin",
    "caps": "capsule",
    "fizz": "effervescent",
    "hydration": "rehydration",
    "ibu": "ibuprofen",
    "mdi": "inhaler",
    "milligram": "mg",
    "normal": "sodium",
    "packets": "sachet",
    "para": "paracetamol",
    "salt": "salts",
    "tabs": "tablet",
    "vit": "vitamin",
    "1g": "1000",
}


def tokenize(value: str) -> list[str]:
    return [
        normalised
        for token in re.findall(r"[a-z0-9]+", value.lower())
        if (normalised := ALIASES.get(token, token)) not in STOP_WORDS
    ]


def _cosine(left: Counter[str], right: Counter[str]) -> float:
    common = set(left) & set(right)
    numerator = sum(left[word] * right[word] for word in common)
    denominator = math.sqrt(sum(value * value for value in left.values())) * math.sqrt(
        sum(value * value for value in right.values())
    )
    return numerator / denominator if denominator else 0.0


@lru_cache(maxsize=1)
def load_catalog() -> list[CatalogProduct]:
    path = Path(__file__).parents[3] / "data" / "catalog" / "products.csv"
    with path.open(newline="", encoding="utf-8") as file:
        return [CatalogProduct.model_validate(row) for row in csv.DictReader(file)]


class ProductMatcher:
    def __init__(self, catalog: list[CatalogProduct] | None = None) -> None:
        self.catalog = catalog or load_catalog()
        self._semantic_model = self._load_semantic_model()

    def _load_semantic_model(self):
        if settings.matching_backend.lower() != "semantic":
            return None
        try:
            from sentence_transformers import SentenceTransformer

            return SentenceTransformer(settings.sentence_transformer_model)
        except ImportError as error:
            raise RuntimeError(
                "MATCHING_BACKEND=semantic requires sentence-transformers. "
                "Install with: pip install -e '.[semantic]'"
            ) from error

    def match(self, query: str, top_k: int = 5) -> list[ProductMatch]:
        query_tokens = tokenize(query)
        query_vector = Counter(query_tokens)
        semantic_scores = (
            self._semantic_scores(query)
            if self._semantic_model
            else [None] * len(self.catalog)
        )
        matches: list[ProductMatch] = []
        for product, semantic_score in zip(self.catalog, semantic_scores, strict=True):
            product_text = " ".join(
                value
                for value in [
                    product.name,
                    product.description,
                    product.brand,
                    product.strength,
                    product.form,
                ]
                if value
            )
            product_tokens = tokenize(product_text)
            lexical_score = _cosine(query_vector, Counter(product_tokens))
            score = semantic_score if semantic_score is not None else lexical_score
            matches.append(
                ProductMatch(
                    product=product,
                    score=round(float(score), 4),
                    lexical_score=round(lexical_score, 4),
                    semantic_score=(
                        round(float(semantic_score), 4)
                        if semantic_score is not None
                        else None
                    ),
                    matched_terms=sorted(set(query_tokens) & set(product_tokens)),
                )
            )
        return sorted(matches, key=lambda result: result.score, reverse=True)[:top_k]

    def _semantic_scores(self, query: str) -> list[float]:
        product_texts = [f"{product.name}. {product.description}" for product in self.catalog]
        embeddings = self._semantic_model.encode([query, *product_texts], normalize_embeddings=True)
        return [max(0.0, float(embeddings[0] @ embedding)) for embedding in embeddings[1:]]
