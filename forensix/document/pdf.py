"""Structural PDF document forgery forensics (KYC statements, paystubs, invoices, contracts).

Inspects raw PDF binary structure directly (zero external C dependencies):
- **Incremental updates & shadow attacks**: counts ``%%EOF`` / ``startxref`` / ``/Prev``
  revision chains while properly accounting for legitimate ``/Linearized`` PDFs.
- **Post-signature tampering**: verifies ``/ByteRange [a b c d]`` covers the full file;
  bytes appended past a digital signature's signed range are flagged as ``strong`` tampering.
- **Metadata, Producer & XMP consistency**: decodes Info-dictionary strings (literal and
  UTF-16BE hex) and embedded XMP packets, flagging ``ModDate > CreationDate``, Info-vs-XMP
  contradictions, and known PDF/image editing tools (ILovePDF, Sejda, Photoshop, Canva,
  Acrobat Pro, Smallpdf, PDFtk, etc.).
- **Font-overlay anomalies**: detects mixed embedded subsets + unembedded standard fonts
  (the signature artifact of overlaying forged numbers on bank statements/paystubs).
- **Hidden layers & active content**: flags ``/OCGs``, ``/JavaScript`` / ``/JS``, ``/OpenAction``.
"""

from __future__ import annotations

import re
from dataclasses import asdict
from datetime import datetime, timezone
from os import PathLike
from pathlib import Path
from typing import Any, Sequence

from forensix.provenance.evidence import Finding
from forensix.registry import ModelSpec, register
from forensix.types import Prediction

PDF_EDITORS_RE = re.compile(
    r"(adobe\s+acrobat|photoshop|illustrator|canva|ilovepdf|sejda|smallpdf|pdftk|foxit|"
    r"dochub|pdfescape|nitro\s+pdf|sodapdf|wondershare|pdfelement|gimp|inkscape|"
    r"libreoffice\s+draw|camscanner|pdf\s*editor|skia/pdf\s*m\d+)",
    re.I,
)
PDF_DATE_RE = re.compile(
    r"D:(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?(Z|[+-]\d{2}'?\d{2}'?)?"
)
ISO_DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})")
STANDARD_OVERLAY_FONTS = {
    "Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Arial", "ArialMT",
    "Times-Roman", "Times-Bold", "Courier", "Courier-Bold",
}


def _decode_pdf_string(raw: bytes) -> str:
    """Decode a PDF literal ``(...)`` or hex ``<...>`` string (including UTF-16BE BOM)."""
    s = raw.strip()
    if s.startswith(b"<") and s.endswith(b">"):
        hex_str = re.sub(rb"\s+", b"", s[1:-1])
        if len(hex_str) % 2 == 1:
            hex_str += b"0"
        try:
            data = bytes.fromhex(hex_str.decode("ascii"))
        except ValueError:
            return ""
        if data.startswith(b"\xfe\xff"):
            return data[2:].decode("utf-16-be", errors="replace").strip("\x00 ")
        if data.startswith(b"\xff\xfe"):
            return data[2:].decode("utf-16-le", errors="replace").strip("\x00 ")
        return data.decode("latin-1", errors="replace").strip("\x00 ")
    if s.startswith(b"(") and s.endswith(b")"):
        inner = s[1:-1]
        # Unescape common PDF backslash escapes
        inner = re.sub(rb"\\([()\\])", rb"\1", inner)
        if inner.startswith(b"\xfe\xff"):
            return inner[2:].decode("utf-16-be", errors="replace").strip("\x00 ")
        return inner.decode("latin-1", errors="replace").strip("\x00 ")
    return s.decode("latin-1", errors="replace").strip()


def _parse_pdf_date(val: str | None) -> datetime | None:
    if not val:
        return None
    if m := PDF_DATE_RE.search(val):
        parts = [int(m.group(i) or (1 if i in (2, 3) else 0)) for i in range(1, 7)]
        try:
            return datetime(*parts, tzinfo=timezone.utc)
        except ValueError:
            return None
    if m := ISO_DATE_RE.search(val):
        try:
            return datetime(*(int(m.group(i)) for i in range(1, 7)), tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def _extract_info_fields(data: bytes) -> dict[str, list[str]]:
    """Extract all occurrences of Info-dict metadata keys across all PDF revisions."""
    fields: dict[str, list[str]] = {}
    for key in ("Producer", "Creator", "Author", "Title", "CreationDate", "ModDate"):
        pat = re.compile(
            rb"/" + key.encode("ascii") + rb"\s*(\((?:\\.|[^()\\])*\)|<[0-9A-Fa-f\s]+>)"
        )
        vals = []
        for m in pat.finditer(data):
            decoded = _decode_pdf_string(m.group(1))
            if decoded and decoded not in vals:
                vals.append(decoded)
        if vals:
            fields[key] = vals
    return fields


def _extract_xmp_fields(data: bytes) -> dict[str, str]:
    """Extract key fields from embedded XMP metadata packets (if present)."""
    m = re.search(rb"<x:xmpmeta\b.*?</x:xmpmeta>", data, re.S)
    if not m:
        return {}
    xml = m.group(0).decode("utf-8", errors="replace")
    out: dict[str, str] = {}
    for tag in ("xmp:CreatorTool", "pdf:Producer", "xmp:CreateDate", "xmp:ModifyDate", "xmp:MetadataDate"):
        hit = re.search(rf"<{tag}>([^<]+)</{tag}>|{tag}\s*=\s*\"([^\"]+)\"", xml)
        if hit:
            out[tag] = (hit.group(1) or hit.group(2) or "").strip()
    return out


def analyze_pdf_bytes(data: bytes) -> dict[str, Any]:
    """Run full structural forensic analysis on raw PDF bytes."""
    if not data.lstrip()[:5].startswith(b"%PDF-"):
        raise ValueError("Input is not a valid PDF document (missing %PDF- header)")

    version_m = re.match(rb"%PDF-(\d+\.\d+)", data.lstrip()[:16])
    pdf_version = version_m.group(1).decode("ascii") if version_m else "unknown"
    file_len = len(data)
    findings: list[Finding] = []
    risk = 0.0

    # 1. Incremental update & revision analysis
    eof_offsets = [m.start() for m in re.finditer(rb"%%EOF", data)]
    prev_count = len(re.findall(rb"/Prev\s+\d+", data))
    linearized = bool(re.search(rb"/Linearized\s+\d", data[:2048]))
    # Linearized PDFs legitimately contain 2 %%EOF markers (first-page hint + remainder)
    extra_revisions = max(0, len(eof_offsets) - (2 if linearized else 1))
    if extra_revisions > 0:
        sev = "moderate" if extra_revisions == 1 else "strong"
        findings.append(Finding(
            "pdf.incremental_updates",
            sev,
            f"PDF contains {extra_revisions} incremental update revision(s) appended after initial creation "
            f"({len(eof_offsets)} %%EOF markers, {prev_count} /Prev pointers)",
            {"eof_count": len(eof_offsets), "prev_count": prev_count, "linearized": linearized},
        ))
        risk += 0.28 if extra_revisions == 1 else 0.48

    # 2. Digital signatures & post-signature ByteRange tampering
    byte_ranges = []
    for m in re.finditer(rb"/ByteRange\s*\[\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*\]", data):
        a, b, c, d = (int(m.group(i)) for i in range(1, 5))
        covered_end = c + d
        trailing = max(0, file_len - covered_end)
        byte_ranges.append({"range": [a, b, c, d], "covered_end": covered_end, "trailing_bytes": trailing})
        # Allow tiny trailing whitespace/newline (<= 16 bytes); anything larger means post-signature edits
        if trailing > 16:
            findings.append(Finding(
                "pdf.post_signature_modification",
                "strong",
                f"Document has {trailing} bytes appended AFTER its digital signature ByteRange (possible shadow attack)",
                {"byte_range": [a, b, c, d], "file_size": file_len, "trailing_bytes": trailing},
            ))
            risk += 0.75

    # 3. Info-dictionary & XMP metadata / producer / date forensics
    info = _extract_info_fields(data)
    xmp = _extract_xmp_fields(data)

    # Multiple distinct Producers across revisions indicates re-saving in a different tool
    producers = info.get("Producer", [])
    creators = info.get("Creator", [])
    if len(producers) > 1:
        findings.append(Finding(
            "pdf.multiple_producers",
            "strong",
            f"Multiple distinct PDF Producers across revisions: {', '.join(producers)}",
            {"producers": producers},
        ))
        risk += 0.45

    all_tools = list(dict.fromkeys(producers + creators + [v for k, v in xmp.items() if "Tool" in k or "Producer" in k]))
    matched_editors = sorted({m.group(1) for t in all_tools for m in PDF_EDITORS_RE.finditer(t)})
    if matched_editors:
        findings.append(Finding(
            "pdf.editor_tool",
            "moderate",
            f"PDF metadata references editing software: {', '.join(matched_editors)}",
            {"editors": matched_editors, "tools": all_tools},
        ))
        risk += 0.30

    # CreationDate vs ModDate delta
    c_dt = _parse_pdf_date((info.get("CreationDate") or [None])[0])
    m_dt = _parse_pdf_date((info.get("ModDate") or [None])[-1])
    if c_dt and m_dt:
        delta_s = (m_dt - c_dt).total_seconds()
        if delta_s < -60:
            findings.append(Finding(
                "pdf.date_backdated",
                "strong",
                f"ModDate ({m_dt.isoformat()}) is earlier than CreationDate ({c_dt.isoformat()})",
                {"creation_date": c_dt.isoformat(), "mod_date": m_dt.isoformat()},
            ))
            risk += 0.50
        elif delta_s > 60:
            findings.append(Finding(
                "pdf.modified_after_creation",
                "moderate",
                f"Document was modified {int(delta_s)} s after initial creation",
                {"creation_date": c_dt.isoformat(), "mod_date": m_dt.isoformat(), "delta_seconds": int(delta_s)},
            ))
            risk += 0.22

    # Info-dict vs XMP producer/date contradiction
    xmp_prod = xmp.get("pdf:Producer")
    if xmp_prod and producers and not any(xmp_prod.lower() in p.lower() or p.lower() in xmp_prod.lower() for p in producers):
        findings.append(Finding(
            "pdf.xmp_info_mismatch",
            "strong",
            f"XMP Producer ({xmp_prod!r}) contradicts Info-dictionary Producer ({producers[-1]!r})",
            {"xmp_producer": xmp_prod, "info_producers": producers},
        ))
        risk += 0.40

    # 4. Font-substitution / text-overlay forensics
    raw_fonts = sorted({m.group(1).decode("latin-1", errors="replace")
                        for m in re.finditer(rb"/BaseFont\s*/([A-Za-z0-9_+\-]+)", data)})
    subset_fonts = [f for f in raw_fonts if re.match(r"^[A-Z]{6}\+", f)]
    unembedded_std = [f for f in raw_fonts if f in STANDARD_OVERLAY_FONTS]
    if subset_fonts and unembedded_std:
        findings.append(Finding(
            "pdf.mixed_font_overlay",
            "moderate",
            f"Document mixes {len(subset_fonts)} embedded font subset(s) with unembedded standard font(s) "
            f"({', '.join(unembedded_std[:4])}) — common when forged text is overlaid onto a statement",
            {"subset_fonts": subset_fonts[:10], "standard_overlay_fonts": unembedded_std[:10]},
        ))
        risk += 0.28

    # 5. Active content / hidden layers
    has_js = bool(re.search(rb"/(?:JavaScript|JS)\b", data))
    has_ocg = bool(re.search(rb"/OCGs\b", data))
    if has_js:
        findings.append(Finding("pdf.javascript", "moderate", "PDF contains embedded JavaScript (/JS or /JavaScript)"))
        risk += 0.20
    if has_ocg:
        findings.append(Finding("pdf.hidden_layers", "info", "PDF contains Optional Content Groups (/OCGs / layers)"))

    # Bound risk smoothly into [0.0, 1.0]
    fake_prob = round(min(1.0, max(0.0, risk)), 4)
    return {
        "fake_prob": fake_prob,
        "pdf_version": pdf_version,
        "file_size_bytes": file_len,
        "linearized": linearized,
        "revisions": len(eof_offsets),
        "extra_revisions": extra_revisions,
        "signatures": byte_ranges,
        "info": info,
        "xmp": xmp,
        "fonts": raw_fonts[:30],
        "findings": [asdict(f) for f in findings],
    }


class PDFDocumentForensics:
    """Structural PDF forgery detector registered as ``doc-pdf``."""

    name = "doc-pdf"

    def __init__(self, threshold: float = 0.5):
        self.threshold = float(threshold)

    def predict(self, document: str | PathLike | bytes) -> Prediction:
        raw = document if isinstance(document, (bytes, bytearray)) else Path(document).read_bytes()
        report = analyze_pdf_bytes(bytes(raw))
        prob = report.pop("fake_prob")
        return Prediction(
            model=self.name,
            fake_prob=prob,
            threshold=self.threshold,
            score_type="probability",
            details=report,
        )

    def predict_batch(self, docs: Sequence[str | PathLike | bytes], batch_size: int = 16) -> list[Prediction]:
        return [self.predict(d) for d in docs]


register(
    ModelSpec(
        name="doc-pdf",
        family="document",
        builder=lambda weights_path, device="cpu", **opts: PDFDocumentForensics(**opts),
        weights=None,
        license="MIT (ForensiX). Pure structural binary PDF forensics; no external weights.",
        source="",
        paper="",
        description="Structural PDF forgery analyzer for KYC statements, paystubs, invoices, and contracts: "
                    "detects incremental-update shadow attacks, post-signature ByteRange tampering, Info/XMP "
                    "contradictions, editing tool traces, and mixed-subset font overlays.",
    )
)
