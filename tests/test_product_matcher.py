from health_ai.product_matcher.matcher import ProductMatcher


def test_ranks_exact_product_tokens_first() -> None:
    results = ProductMatcher().match("paracetamol 500 mg oral tablets", top_k=1)

    assert results[0].product.sku == "MED-001"
    assert results[0].score > 0


def test_returns_requested_number_of_matches() -> None:
    assert len(ProductMatcher().match("antibiotic oral", top_k=3)) == 3
