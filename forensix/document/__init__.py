"""Document and PDF forgery forensics."""

from forensix.document import pdf  # noqa: F401  (registers doc-pdf)
from forensix.document.pdf import PDFDocumentForensics, analyze_pdf_bytes

__all__ = ["PDFDocumentForensics", "analyze_pdf_bytes"]
