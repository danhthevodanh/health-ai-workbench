import json
import statistics
import time
from pathlib import Path

from health_ai.document_extractor.extractor import RuleBasedExtractor
from health_ai.product_matcher.matcher import ProductMatcher

ROOT = Path(__file__).parents[1]


def document_evaluation() -> dict[str, float | int]:
    cases = json.loads((ROOT / "data/evaluation/document_cases.json").read_text())
    extractor = RuleBasedExtractor()
    correct = total = 0
    latencies = []
    for case in cases:
        start = time.perf_counter()
        actual = extractor.extract(case["ocr_text"]).fields.model_dump()
        latencies.append((time.perf_counter() - start) * 1000)
        for field, expected in case["expected"].items():
            correct += actual[field] == expected
            total += 1
    return {
        "cases": len(cases),
        "field_accuracy": round(correct / total, 3),
        "p50_latency_ms": round(statistics.median(latencies), 2),
    }


def product_evaluation() -> dict[str, float | int]:
    cases = json.loads((ROOT / "data/evaluation/product_cases.json").read_text())
    matcher = ProductMatcher()
    hits_at_1 = hits_at_3 = 0
    latencies = []
    for case in cases:
        start = time.perf_counter()
        matches = matcher.match(case["query"], top_k=3)
        latencies.append((time.perf_counter() - start) * 1000)
        skus = [item.product.sku for item in matches]
        hits_at_1 += skus[0] == case["expected_sku"]
        hits_at_3 += case["expected_sku"] in skus
    return {
        "cases": len(cases),
        "precision_at_1": round(hits_at_1 / len(cases), 3),
        "recall_at_3": round(hits_at_3 / len(cases), 3),
        "p50_latency_ms": round(statistics.median(latencies), 2),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {"documents": document_evaluation(), "products": product_evaluation()},
            indent=2,
        )
    )
