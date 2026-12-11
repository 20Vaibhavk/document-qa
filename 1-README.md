# Document Q&A

Upload a PDF, get answers to questions about it, with every answer pointing at the page and line it came from.

Built as a small, readable pipeline: OCR, extraction verification, chunking, retrieval, extractive answering. Every stage is one module and every stage is tested.

## Why the verification step exists

OCR fails quietly. A scanned page can come back as 400 characters of punctuation noise and still look like "text" to a length check, and then an answer gets built on garbage. So each page is scored before anything is indexed, and pages that fail are never searched.

| Check | Threshold | Why |
| --- | --- | --- |
| Words on the page | at least 8 | a page with fewer real words is not indexable content |
| Alphanumeric ratio | at least 0.55 | catches pages of `### ??? ---` noise |
| Unmapped characters | at most 2% | catches broken font encodings |
| Tesseract mean confidence | at least 55 | OCR pages only; low confidence means a bad scan |

A document is accepted if at least one page passes. The response says exactly which pages were indexed and which were skipped, with the reason for each.

## How it works

```
PDF bytes
  -> ocr.py       text layer if the page has one, else rasterise + Tesseract
  -> verify.py    score every page, drop the ones that fail
  -> index.py     overlapping line-window chunks, TF-IDF vectors, cosine search
  -> answer.py    score sentences in the retrieved chunks, return them with citations
  -> app.py       FastAPI endpoints
```

Citations are `page`, `line_start` and `line_end`, taken from the chunk the sentence was found in. Answers are extracted verbatim, never paraphrased, so any sentence in an answer can be checked against the document by opening that page.

## Run it

Local:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```

Docker:

```bash
docker build -t docqa .
docker run -p 8000:8000 docqa
```

## API

Upload and index a document:

```bash
curl -s -X POST -F "file=@agreement.pdf;type=application/pdf" http://localhost:8000/documents
```

```json
{
  "id": "16d09417320c",
  "pages": 3,
  "indexed_pages": [1, 2, 3],
  "failed_pages": [],
  "chunks": 12,
  "verification": [{"page": 1, "source": "text_layer", "words": 184, "alnum_ratio": 0.79, "passed": true, "reasons": []}]
}
```

Ask a question:

```bash
curl -s -X POST -H 'Content-Type: application/json' \
  -d '{"question":"what is the total amount due"}' \
  http://localhost:8000/documents/16d09417320c/ask
```

```json
{
  "question": "what is the total amount due",
  "answer": "The total amount due is rupees twelve thousand.",
  "supported": true,
  "citations": [{"page": 1, "line_start": 3, "line_end": 3, "text": "The total amount due is rupees twelve thousand.", "score": 0.53}]
}
```

`supported` is `false` when nothing in the document clears the relevance floor. That is a real answer, not an error: the document does not contain the answer.

Other endpoints: `GET /health`, `GET /documents/{id}`.

## Tests

```bash
python -m pytest -q
```

11 tests covering the text-layer path, the OCR fallback (skipped when Tesseract is not installed), verification thresholds, chunk line ranges, citation page and line accuracy, the "not in the document" case, the HTTP endpoints and index persistence.

## Limitations

These are real and worth knowing before trusting the output:

- **The vectors are TF-IDF, not neural embeddings.** No model download, no API key, runs offline. It matches words and word pairs, so a question phrased with different vocabulary than the document can miss. `VectorStore` is the only class that has to change to swap in sentence-transformers.
- **Answers are extractive.** The best-matching sentences are returned verbatim. There is no LLM writing prose, so multi-document synthesis and arithmetic over the text are out of scope.
- **OCR quality is the ceiling.** Tesseract handles clean scans of printed English well; handwriting, rotated pages, unusual fonts and tables with merged cells degrade. The verification step will reject pages it scores as garbage, but a confidently wrong OCR pass can still get through.
- **English only.** No language pack is installed.
- **Tables and layout are flattened.** Line structure comes from Tesseract's line boxes or the PDF text layer, so a table becomes a run of lines, and a question that needs a column meaning can be answered from the wrong cell.
- **Documents live in memory.** One process, no persistence, no cleanup, 15 MB upload cap. Restarting the server drops everything. A real deployment needs object storage, a persistent index and a job queue for large files.
- **No authentication or rate limiting.** Do not expose this to the internet as is.
- **Sentence splitting is regex-based**, so abbreviations and decimals can split a sentence oddly. It affects answer formatting, not retrieval.

## License

MIT
