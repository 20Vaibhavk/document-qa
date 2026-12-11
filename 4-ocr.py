"""Text extraction for PDFs, with a page-level OCR fallback.

A PDF page either carries a real text layer (digital documents) or it does not
(scans, photos, exports that rasterised their text). We read the text layer
first because it is exact and cheap. Only when a page comes back nearly empty
do we rasterise it and run Tesseract, and then we keep Tesseract's per-line
confidence so the caller can judge the result.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import pymupdf
import pytesseract
from PIL import Image

# A page with fewer than this many characters in its text layer is treated as
# "no usable text layer" and gets OCR. 40 is roughly two short lines.
MIN_TEXT_LAYER_CHARS = 40

OCR_DPI = 200


@dataclass
class PageText:
    """Extracted text for one page, plus where it came from."""

    page: int  # 1-based page number
    lines: list[str] = field(default_factory=list)
    source: str = "empty"  # "text_layer" | "ocr" | "empty"
    ocr_confidence: float | None = None  # mean word confidence, OCR pages only

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def _ocr_page(page: "pymupdf.Page", dpi: int) -> tuple[list[str], float | None]:
    """Rasterise one page and OCR it, rebuilding lines from Tesseract's boxes."""
    pix = page.get_pixmap(dpi=dpi)
    image = Image.open(io.BytesIO(pix.tobytes("png")))
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)

    # Tesseract returns words in reading order, each tagged with the block,
    # paragraph and line it belongs to. Grouping on that key rebuilds lines.
    lines: dict[tuple[int, int, int], list[str]] = {}
    confidences: list[float] = []
    for i, word in enumerate(data["text"]):
        word = word.strip()
        if not word:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
        conf = float(data["conf"][i])
        if conf >= 0:  # Tesseract uses -1 for non-word rows
            confidences.append(conf)

    ordered = [" ".join(words) for _, words in sorted(lines.items())]
    mean_conf = sum(confidences) / len(confidences) if confidences else None
    return ordered, mean_conf


def extract_pages(pdf_bytes: bytes, dpi: int = OCR_DPI) -> list[PageText]:
    """Return one PageText per page. Never raises on unreadable pages."""
    document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pages: list[PageText] = []

    for number, page in enumerate(document, start=1):
        layer = page.get_text("text").strip()
        if len(layer) >= MIN_TEXT_LAYER_CHARS:
            pages.append(
                PageText(page=number, lines=layer.splitlines(), source="text_layer")
            )
            continue

        ocr_lines, confidence = _ocr_page(page, dpi)
        pages.append(
            PageText(
                page=number,
                lines=ocr_lines,
                source="ocr" if ocr_lines else "empty",
                ocr_confidence=confidence,
            )
        )

    document.close()
    return pages
