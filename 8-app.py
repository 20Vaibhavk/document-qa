"""Document Q&A over OCR'd PDFs: upload, verify, index, ask.

Run: uvicorn app:app --reload
"""

from __future__ import annotations

import uuid
from dataclasses import asdict

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from answer import answer_question
from index import VectorStore, chunk_pages
from ocr import extract_pages
from verify import verify_document

MAX_UPLOAD_BYTES = 15 * 1024 * 1024

app = FastAPI(title="Document Q&A", version="1.0.0")

# One process, one dictionary: documents live in memory for the life of the
# server. See README (Limitations) for what a real deployment needs instead.
DOCUMENTS: dict[str, dict] = {}


class AskRequest(BaseModel):
    question: str
    k: int = 3


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "documents": len(DOCUMENTS)}


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)) -> dict:
    """Ingest a PDF: OCR where needed, verify, then index the usable pages."""
    if file.content_type not in {"application/pdf", "application/octet-stream"}:
        raise HTTPException(status_code=415, detail="upload a PDF")

    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="file too large (15 MB limit)")

    try:
        pages = extract_pages(raw)
    except Exception as exc:  # a broken PDF should be a 400, not a 500
        raise HTTPException(status_code=400, detail=f"could not read PDF: {exc}") from exc

    report = verify_document(pages)
    if not report.passed:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "no page passed extraction verification",
                "pages": [asdict(p) for p in report.pages],
            },
        )

    usable = [p for p in pages if p.page in report.indexed_pages]
    chunks = chunk_pages(usable)
    store = VectorStore()
    store.build(chunks)

    doc_id = uuid.uuid4().hex[:12]
    DOCUMENTS[doc_id] = {
        "id": doc_id,
        "filename": file.filename,
        "pages": len(pages),
        "indexed_pages": report.indexed_pages,
        "chunks": len(chunks),
        "verification": [asdict(p) for p in report.pages],
        "store": store,
    }

    return {
        "id": doc_id,
        "filename": file.filename,
        "pages": len(pages),
        "indexed_pages": report.indexed_pages,
        "failed_pages": report.failed_pages,
        "chunks": len(chunks),
        "verification": [asdict(p) for p in report.pages],
    }


@app.get("/documents/{doc_id}")
def get_document(doc_id: str) -> dict:
    doc = DOCUMENTS.get(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="unknown document")
    return {key: value for key, value in doc.items() if key != "store"}


@app.post("/documents/{doc_id}/ask")
def ask(doc_id: str, request: AskRequest) -> dict:
    doc = DOCUMENTS.get(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="unknown document")
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question is empty")

    result = answer_question(request.question, doc["store"], k=max(1, min(request.k, 8)))
    return {
        "question": result.question,
        "answer": result.answer,
        "supported": result.supported,
        "citations": [asdict(c) for c in result.citations],
    }
