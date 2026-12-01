import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Health AI Workbench", page_icon="🩺")
st.title("Health AI Workbench")
st.caption("Synthetic-data demo: document extraction and healthcare product matching.")

document_tab, product_tab = st.tabs(["Document extractor", "Product matcher"])
with document_tab:
    text = st.text_area(
        "Paste OCR text",
        "PHARMACY LICENSE\nLicensee: Acme Pharmacy Ltd\nLicense Number: PH-2025-042\n"
        "Issue Date: 2025-01-15\nExpiry Date: 2027-01-14\nAddress: 10 Example Street, Hanoi",
        height=190,
    )
    if st.button("Extract fields", type="primary"):
        response = requests.post(
            f"{API_URL}/v1/documents/extract-text",
            json={"ocr_text": text},
            timeout=30,
        )
        if response.ok:
            st.json(response.json())
        else:
            st.error(response.text)

with product_tab:
    query = st.text_input("Messy supplier product name", "para 500mg tabs 100")
    if st.button("Find products"):
        response = requests.post(
            f"{API_URL}/v1/products/match", json={"query": query, "top_k": 5}, timeout=30
        )
        if response.ok:
            st.dataframe(
                [
                    {
                        "SKU": item["product"]["sku"],
                        "Product": item["product"]["name"],
                        "Score": item["score"],
                    }
                    for item in response.json()
                ],
                use_container_width=True,
            )
        else:
            st.error(response.text)
