"""Extraction quality checks.

OCR fails quietly: a page can come back with 400 characters of punctuation
noise and look fine to a length check. Before anything is indexed we score each
page and refuse to index the ones that fail, so an answer can never be built on
text we know is garbage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ocr import PageText

MIN_WORDS = 8  # a page with fewer real words is not indexable content
MIN_ALNUM_RATIO = 0.55  # share of characters that are letters or digits
MAX_REPLACEMENT_RATIO = 0.02  # share of U+FFFD and other unmapped characters
MIN_OCR_CONFIDENCE = 55.0  # Tesseract mean word confidence, 0-100


@dataclass
class PageReport:
    page: int
    source: str
    chars: int
    words: int
    alnum_ratio: float
    replacement_ratio: float
    ocr_confidence: float | None
    passed: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class DocumentReport:
    passed: bool
    pages: list[PageReport]

    @property
    def indexed_pages(self) -> list[int]:
        return [p.page for p in self.pages if p.passed]

    @property
    def failed_pages(self) -> list[int]:
        return [p.page for p in self.pages if not p.passed]


def _ratio(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def verify_page(page: PageText) -> PageReport:
    text = page.text
    chars = len(text)
    words = len(text.split())
    alnum = sum(1 for ch in text if ch.isalnum())
    bad = text.count("\ufffd") + sum(
        1 for ch in text if not (ch.isalnum() or ch.isspace() or ch in ".,;:()[]{}-/'\"%$&@#*+=<>!?|~`^")
    )

    report = PageReport(
        page=page.page,
        source=page.source,
        chars=chars,
        words=words,
        alnum_ratio=round(_ratio(alnum, chars), 3),
        replacement_ratio=round(_ratio(bad, chars), 3),
        ocr_confidence=None if page.ocr_confidence is None else round(page.ocr_confidence, 1),
        passed=True,
    )

    if page.source == "empty" or words < MIN_WORDS:
        report.passed = False
        report.reasons.append(f"too few words ({words} < {MIN_WORDS})")
    if report.alnum_ratio < MIN_ALNUM_RATIO:
        report.passed = False
        report.reasons.append(
            f"mostly non-alphanumeric text ({report.alnum_ratio} < {MIN_ALNUM_RATIO})"
        )
    if report.replacement_ratio > MAX_REPLACEMENT_RATIO:
        report.passed = False
        report.reasons.append(
            f"too many unmapped characters ({report.replacement_ratio} > {MAX_REPLACEMENT_RATIO})"
        )
    if page.ocr_confidence is not None and page.ocr_confidence < MIN_OCR_CONFIDENCE:
        report.passed = False
        report.reasons.append(
            f"low OCR confidence ({report.ocr_confidence} < {MIN_OCR_CONFIDENCE})"
        )

    return report


def verify_document(pages: list[PageText]) -> DocumentReport:
    """Verify every page. A document passes if at least one page is usable."""
    reports = [verify_page(p) for p in pages]
    return DocumentReport(passed=any(r.passed for r in reports), pages=reports)
