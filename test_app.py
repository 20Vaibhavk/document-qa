"""End-to-end tests: a real PDF in, verified chunks and cited answers out."""

from __future__ import annotations

import io

import pymupdf
import pytest
from fastapi.testclient import TestClient

from answer import answer_question
from app import app
from index import VectorStore, chunk_pages
from ocr import PageText, extract_pages
from verify import verify_document, verify_page

client = TestClient(app)

PAGE_ONE = (
    "ACME SUPPLY AGREEMENT\n"
    "This agreement is dated 3 March 2026 between Acme Components and Northwind Traders.\n"
    "Delivery of all goods takes place at the Buyer's warehouse in Pune.\n"
    "The Supplier shall deliver within thirty days of a written purchase order.\n"
    "Payment terms are net forty five days from the date of the invoice.\n"
)
PAGE_TWO = (
    "SCHEDULE A - PRICING\n"
    "The unit price for the standard bracket is rupees four hundred and twenty.\n"
    "Volume discount of seven percent applies above ten thousand units.\n"
    "Prices are fixed for the first twelve months of the agreement.\n"
    "Either party may terminate with ninety days written notice.\n"
)


def make_pdf(pages: list[str]) -> bytes:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 520, 720), text, fontsize=11)
    return document.tobytes()


def test_extract_keeps_page_numbers_and_text_layer():
    pages = extract_pages(make_pdf([PAGE_ONE, PAGE_TWO]))
    assert [p.page for p in pages] == [1, 2]
    assert all(p.source == "text_layer" for p in pages)
    assert "Northwind" in pages[0].text


def test_verification_rejects_blank_page():
    pages = extract_pages(make_pdf([PAGE_ONE, ""]))
    report = verify_document(pages)
    assert report.passed is True  # page 1 is fine
    assert report.failed_pages == [2]
    assert "too few words" in report.pages[1].reasons[0]


def test_verification_flags_noise():
    noisy = PageText(page=1, lines=["###### ????? ----- ....."], source="text_layer")
    report = verify_page(noisy)
    assert report.passed is False
    assert any("non-alphanumeric" in reason for reason in report.reasons)


def test_chunks_carry_page_and_line_ranges():
    pages = [PageText(page=1, lines=[f"line {i}" for i in range(1, 13)], source="text_layer")]
    chunks = chunk_pages(pages, chunk_lines=6, overlap=1)
    assert chunks[0].start_line == 1 and chunks[0].end_line == 6
    assert chunks[1].start_line == 6  # one line of overlap
    assert all(c.page == 1 for c in chunks)


def test_answer_cites_the_right_page():
    pages = extract_pages(make_pdf([PAGE_ONE, PAGE_TWO]))
    store = VectorStore()
    store.build(chunk_pages(pages))
    result = answer_question("what is the unit price of the standard bracket", store)
    assert result.supported is True
    assert result.citations[0].page == 2
    assert "four hundred and twenty" in result.answer


def test_unrelated_question_is_not_answered():
    pages = extract_pages(make_pdf([PAGE_ONE]))
    store = VectorStore()
    store.build(chunk_pages(pages))
    result = answer_question("who won the football world cup", store)
    assert result.supported is False
    assert result.citations == []


def test_upload_and_ask_endpoint():
    response = client.post(
        "/documents",
        files={"file": ("agreement.pdf", io.BytesIO(make_pdf([PAGE_ONE, PAGE_TWO])), "application/pdf")},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["indexed_pages"] == [1, 2]
    assert body["chunks"] > 0

    asked = client.post(
        f"/documents/{body['id']}/ask",
        json={"question": "how many days notice to terminate", "k": 3},
    )
    assert asked.status_code == 200, asked.text
    answer = asked.json()
    assert answer["supported"] is True
    assert any("ninety days" in c["text"] for c in answer["citations"])
    assert answer["citations"][0]["page"] == 2


def test_rejects_non_pdf():
    response = client.post(
        "/documents", files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")}
    )
    assert response.status_code == 415


def test_store_roundtrip(tmp_path):
    pages = extract_pages(make_pdf([PAGE_ONE]))
    store = VectorStore()
    store.build(chunk_pages(pages))
    path = str(tmp_path / "index.joblib")
    store.save(path)
    loaded = VectorStore.load(path)
    assert loaded.search("payment terms", k=1)[0][1].text == store.search("payment terms", k=1)[0][1].text


def _scanned_pdf(text: str) -> bytes:
    """A page whose text exists only as pixels, so the text layer is empty."""
    source = pymupdf.open()
    page = source.new_page()
    page.insert_textbox(pymupdf.Rect(72, 72, 520, 720), text, fontsize=14)
    pixmap = page.get_pixmap(dpi=200)
    image = pixmap.tobytes("png")

    scanned = pymupdf.open()
    target = scanned.new_page()
    target.insert_image(target.rect, stream=image)
    return scanned.tobytes()


@pytest.mark.skipif(
    __import__("shutil").which("tesseract") is None,
    reason="tesseract is not installed",
)
def test_ocr_fallback_reads_a_scanned_page():
    pages = extract_pages(_scanned_pdf(PAGE_TWO))
    assert pages[0].source == "ocr"
    assert pages[0].ocr_confidence is not None
    assert "PRICING" in pages[0].text.upper()
    assert verify_page(pages[0]).passed is True


def test_multiline_sentence_reports_full_line_span():
    page = PageText(
        page=3,
        lines=[
            "Total amount due is rupees twelve thousand",
            "and payable within thirty days of the invoice date",
            "Late payment attracts interest.",
        ],
        source="text_layer",
    )
    store = VectorStore()
    store.build(chunk_pages([page]))
    result = answer_question("what is the total amount due", store)
    assert result.supported is True
    top = result.citations[0]
    assert top.page == 3
    assert top.line_start == 1 and top.line_end >= 1
