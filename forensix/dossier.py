"""Court-admissible cryptographic forensic dossiers & chain-of-custody reporting.

Generates tamper-evident forensic reports in three formats:
1. **JSON-LD** (``build_dossier``): W3C-aligned structured provenance bundle with
   intake SHA-256 & SHA-512 hashes, exact model versions & weight SHA-256 hashes,
   runtime metadata, evidence, policy verdict, explicit methodological limitations,
   and optional cryptographic signature (``sign_dossier`` / ``verify_dossier``).
2. **Self-contained HTML** (``dossier_to_html``): Print-ready forensic dossier
   (cleanly printable to PDF) with embedded base64 localization heatmap overlays
   when available.
3. **Markdown** (``dossier_to_markdown``): Concise case-management / SIEM summary.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import io
import json
import platform
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Mapping

from forensix.policy import evaluate_policy
from forensix.registry import get_spec
from forensix.types import Prediction

DOSSIER_SCHEMA = "https://forensix.dev/schemas/forensic-dossier/v1"

STANDARD_LIMITATIONS = (
    "Statistical deepfake detectors estimate likelihood from learned visual, acoustic, or physical "
    "cues; they cannot provide mathematical certainty on their own and remain subject to domain shift, "
    "heavy recompression, and unseen generative models.",
    "Absence of Content Credentials (C2PA) or invisible watermarks does not prove authenticity: most "
    "social platforms and messaging apps strip metadata and degrade watermarks during re-encoding.",
    "Operating thresholds and false-alarm rates depend on domain-matched calibration data; uncalibrated "
    "scores should be corroborated with independent evidence before adverse legal or operational action.",
)


def _hash_file(path: Path) -> tuple[str, str, int]:
    h256 = hashlib.sha256()
    h512 = hashlib.sha512()
    size = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h256.update(chunk)
            h512.update(chunk)
            size += len(chunk)
    return h256.hexdigest(), h512.hexdigest(), size


def _forensix_version() -> str:
    try:
        from importlib.metadata import version

        return version("forensix")
    except Exception:
        return "0.1.0"


def _model_provenance(model_names: list[str]) -> list[dict[str, Any]]:
    records = []
    for name in model_names:
        try:
            spec = get_spec(name)
            records.append({
                "name": spec.name,
                "family": spec.family,
                "license": spec.license,
                "paper": spec.paper,
                "weights_sha256": spec.weights.sha256 if spec.weights else None,
                "extra_weights_sha256": [w.sha256 for w in spec.extra_weights],
            })
        except KeyError:
            records.append({"name": name, "family": "custom_or_fusion"})
    return records


def _serialize_results(results: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, val in results.items():
        if isinstance(val, Prediction):
            out[name] = {
                "status": "ok",
                "score": val.fake_prob,
                "score_type": val.score_type,
                "threshold": val.threshold,
                "label": val.label,
                "n_segments": len(val.segment_fake_probs),
                "details": val.details,
            }
        else:
            out[name] = dict(val)
    return out


def _canonical_bytes(dossier: Mapping[str, Any]) -> bytes:
    """Deterministic UTF-8 JSON bytes excluding the ``signature`` block."""
    body = {k: v for k, v in dossier.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def sign_dossier(dossier: dict[str, Any], secret: str, key_id: str = "default") -> dict[str, Any]:
    """Attach a tamper-evident HMAC-SHA256 integrity signature over the canonical dossier."""
    signed = {k: v for k, v in dossier.items() if k != "signature"}
    canonical = _canonical_bytes(signed)
    content_sha256 = hashlib.sha256(canonical).hexdigest()
    mac = hmac.new(secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    signed["signature"] = {
        "algorithm": "HMAC-SHA256",
        "key_id": key_id,
        "signed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "content_sha256": content_sha256,
        "value": mac,
    }
    return signed


def verify_dossier(dossier: Mapping[str, Any], secret: str) -> bool:
    """Verify a signed dossier's canonical content hash and HMAC-SHA256 signature."""
    sig = dossier.get("signature")
    if not isinstance(sig, Mapping) or sig.get("algorithm") != "HMAC-SHA256":
        return False
    canonical = _canonical_bytes(dossier)
    expected_hash = hashlib.sha256(canonical).hexdigest()
    expected_mac = hmac.new(secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    return (
        hmac.compare_digest(expected_hash, str(sig.get("content_sha256") or ""))
        and hmac.compare_digest(expected_mac, str(sig.get("value") or ""))
    )


def build_dossier(
    *,
    results: Mapping[str, Any],
    media_path: str | Path | None = None,
    filename: str | None = None,
    sha256: str | None = None,
    sha512: str | None = None,
    file_size_bytes: int | None = None,
    media_info: Mapping[str, Any] | None = None,
    verdict: Mapping[str, Any] | None = None,
    policy: str = "default",
    case_id: str | None = None,
    analyst: str | None = None,
    notes: str | None = None,
    signing_secret: str | None = None,
    signing_key_id: str = "default",
    embed_heatmap: bool = True,
) -> dict[str, Any]:
    """Build a complete JSON-LD forensic dossier with chain-of-custody metadata."""
    path = Path(media_path) if media_path else None
    if path is not None and path.is_file():
        f256, f512, fsize = _hash_file(path)
        sha256 = sha256 or f256
        sha512 = sha512 or f512
        file_size_bytes = file_size_bytes if file_size_bytes is not None else fsize
        filename = filename or path.name

    norm_results = _serialize_results(results)
    final_verdict = dict(verdict) if verdict is not None else evaluate_policy(results, policy)

    # Optionally render a base64 PNG forensic heatmap overlay if img-localize produced a heatmap
    artifacts: dict[str, str] = {}
    if embed_heatmap and path is not None and path.is_file():
        loc = norm_results.get("img-localize")
        hm = (loc.get("details") or {}).get("heatmap") if isinstance(loc, Mapping) else None
        if hm is not None:
            try:
                from forensix.image.localize import render_heatmap_overlay

                overlay = render_heatmap_overlay(path, hm)
                buf = io.BytesIO()
                overlay.save(buf, format="PNG")
                artifacts["localization_overlay_png_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")
            except Exception:
                pass

    import torch

    dossier: dict[str, Any] = {
        "@context": [
            "https://www.w3.org/ns/credentials/v2",
            {"forensix": DOSSIER_SCHEMA},
        ],
        "type": "ForensiXForensicDossier",
        "dossier_id": uuid.uuid4().hex,
        "case_id": case_id,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "analyst": analyst,
        "notes": notes,
        "chain_of_custody": {
            "filename": filename,
            "file_size_bytes": file_size_bytes,
            "sha256": sha256,
            "sha512": sha512,
            "media": dict(media_info) if media_info else None,
        },
        "environment": {
            "forensix_version": _forensix_version(),
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "platform": platform.platform(),
        },
        "models": _model_provenance(list(norm_results.keys())),
        "verdict": final_verdict,
        "evidence": norm_results,
        "artifacts": artifacts,
        "limitations": list(STANDARD_LIMITATIONS),
    }
    if signing_secret:
        dossier = sign_dossier(dossier, signing_secret, key_id=signing_key_id)
    return dossier


def dossier_to_markdown(dossier: Mapping[str, Any]) -> str:
    """Render a forensic dossier as clean Markdown for case management or audit logs."""
    coc = dossier.get("chain_of_custody") or {}
    v = dossier.get("verdict") or {}
    lines = [
        f"# ForensiX Forensic Dossier (`{dossier.get('dossier_id')}`)",
        "",
        f"- **Generated (UTC):** {dossier.get('generated_at')}",
        f"- **Case ID:** {dossier.get('case_id') or '—'}",
        f"- **Analyst:** {dossier.get('analyst') or '—'}",
        "",
        "## Executive Verdict",
        f"- **Policy:** `{v.get('policy', 'default')}`",
        f"- **Action:** **{v.get('action', 'unknown')}**",
        f"- **Verdict:** **{v.get('verdict', 'unknown')}** (confidence: `{v.get('confidence', 'unknown')}`, "
        f"risk score: `{v.get('risk_score')}`)",
        f"- **Primary Tier:** `{v.get('primary_tier', 'none')}`",
    ]
    for r in v.get("reasons") or []:
        lines.append(f"  - {r}")
    if v.get("conflicts"):
        lines.append("- **Conflicts Detected:**")
        for c in v["conflicts"]:
            lines.append(f"  - ⚠️ {c}")

    lines += [
        "",
        "## Chain of Custody",
        f"- **Filename:** `{coc.get('filename') or '—'}`",
        f"- **Size (bytes):** `{coc.get('file_size_bytes')}`",
        f"- **SHA-256:** `{coc.get('sha256') or '—'}`",
        f"- **SHA-512:** `{coc.get('sha512') or '—'}`",
        "",
        "## Detector & Provenance Evidence",
        "| Model | Status | Score | Threshold | Label |",
        "|---|---|---|---|---|",
    ]
    for name, ev in (dossier.get("evidence") or {}).items():
        lines.append(
            f"| `{name}` | {ev.get('status')} | {ev.get('score')} | {ev.get('threshold')} | {ev.get('label')} |"
        )

    sig = dossier.get("signature")
    if sig:
        lines += [
            "",
            "## Cryptographic Integrity Signature",
            f"- **Algorithm:** `{sig.get('algorithm')}` (key_id: `{sig.get('key_id')}`)",
            f"- **Signed At:** `{sig.get('signed_at')}`",
            f"- **Content SHA-256:** `{sig.get('content_sha256')}`",
            f"- **Signature:** `{sig.get('value')}`",
        ]

    lines += ["", "## Methodology & Limitations"]
    for lim in dossier.get("limitations") or []:
        lines.append(f"- {lim}")
    return "\n".join(lines) + "\n"


def dossier_to_html(dossier: Mapping[str, Any]) -> str:
    """Render a self-contained, XSS-safe, print-to-PDF-ready HTML forensic dossier."""
    esc = html.escape
    coc = dossier.get("chain_of_custody") or {}
    v = dossier.get("verdict") or {}
    env = dossier.get("environment") or {}
    sig = dossier.get("signature")
    artifacts = dossier.get("artifacts") or {}

    verdict_val = str(v.get("verdict") or "unknown")
    badge_color = {"fake": "#b91c1c", "real": "#15803d", "conflict": "#c2410c", "uncertain": "#a16207"}.get(
        verdict_val, "#334155"
    )

    ev_rows = []
    for name, ev in (dossier.get("evidence") or {}).items():
        ev_rows.append(
            f"<tr><td><code>{esc(str(name))}</code></td>"
            f"<td>{esc(str(ev.get('status', '')))}</td>"
            f"<td>{esc(str(ev.get('score', '')))}</td>"
            f"<td>{esc(str(ev.get('threshold', '')))}</td>"
            f"<td><strong>{esc(str(ev.get('label', '')))}</strong></td></tr>"
        )

    model_rows = []
    for m in dossier.get("models") or []:
        model_rows.append(
            f"<tr><td><code>{esc(str(m.get('name', '')))}</code></td>"
            f"<td>{esc(str(m.get('family', '')))}</td>"
            f"<td>{esc(str(m.get('license', '')))}</td>"
            f"<td><code>{esc(str(m.get('weights_sha256') or 'none'))}</code></td></tr>"
        )

    reasons_html = "".join(f"<li>{esc(str(r))}</li>" for r in (v.get("reasons") or []))
    conflicts_html = (
        "<h3>Conflicts</h3><ul>" + "".join(f"<li>{esc(str(c))}</li>" for c in v["conflicts"]) + "</ul>"
        if v.get("conflicts")
        else ""
    )
    overlay_html = ""
    if b64 := artifacts.get("localization_overlay_png_base64"):
        overlay_html = (
            "<h2>Visual Forensic Localization Overlay</h2>"
            f'<img src="data:image/png;base64,{b64}" alt="Localization heatmap overlay" '
            'style="max-width:480px;border:1px solid #cbd5e1;border-radius:6px;" />'
        )
    sig_html = ""
    if sig:
        sig_html = (
            "<h2>Cryptographic Integrity Signature</h2>"
            f"<pre>Algorithm:      {esc(str(sig.get('algorithm')))} (key_id={esc(str(sig.get('key_id')))})\n"
            f"Signed At:      {esc(str(sig.get('signed_at')))}\n"
            f"Content SHA256: {esc(str(sig.get('content_sha256')))}\n"
            f"Signature:      {esc(str(sig.get('value')))}</pre>"
        )
    lim_html = "".join(f"<li>{esc(str(lim))}</li>" for lim in (dossier.get("limitations") or []))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>ForensiX Forensic Dossier — {esc(str(dossier.get('dossier_id')))}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; max-width: 920px; margin: 28px auto; padding: 0 20px; line-height: 1.5; }}
  h1 {{ border-bottom: 2px solid #0f172a; padding-bottom: 8px; margin-bottom: 6px; }}
  h2 {{ margin-top: 26px; border-bottom: 1px solid #e2e8f0; padding-bottom: 4px; }}
  .badge {{ display: inline-block; padding: 4px 12px; border-radius: 999px; color: #fff; background: {badge_color}; font-weight: 700; text-transform: uppercase; font-size: 0.9rem; }}
  .meta {{ color: #475569; font-size: 0.9rem; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 0.9rem; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 6px 10px; text-align: left; }}
  th {{ background: #f8fafc; }}
  pre, code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85rem; word-break: break-all; }}
  pre {{ background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; }}
  @media print {{ body {{ margin: 0; max-width: none; }} }}
</style>
</head>
<body>
  <h1>ForensiX Forensic Examination Dossier</h1>
  <p class="meta">Dossier ID: <code>{esc(str(dossier.get('dossier_id')))}</code> · Case: <code>{esc(str(dossier.get('case_id') or '—'))}</code> · Generated: {esc(str(dossier.get('generated_at')))} · ForensiX {esc(str(env.get('forensix_version')))}</p>
  <h2>Executive Verdict</h2>
  <p><span class="badge">{esc(verdict_val)}</span> &nbsp; Action: <strong>{esc(str(v.get('action')))}</strong> · Policy: <code>{esc(str(v.get('policy')))}</code> · Confidence: <code>{esc(str(v.get('confidence')))}</code> · Risk Score: <code>{esc(str(v.get('risk_score')))}</code></p>
  <ul>{reasons_html}</ul>
  {conflicts_html}
  <h2>Chain of Custody</h2>
  <table>
    <tr><th>Filename</th><td><code>{esc(str(coc.get('filename') or '—'))}</code></td></tr>
    <tr><th>File Size</th><td>{esc(str(coc.get('file_size_bytes')))} bytes</td></tr>
    <tr><th>SHA-256</th><td><code>{esc(str(coc.get('sha256') or '—'))}</code></td></tr>
    <tr><th>SHA-512</th><td><code>{esc(str(coc.get('sha512') or '—'))}</code></td></tr>
  </table>
  <h2>Evidence Summary</h2>
  <table>
    <thead><tr><th>Model</th><th>Status</th><th>Score</th><th>Threshold</th><th>Label</th></tr></thead>
    <tbody>{''.join(ev_rows)}</tbody>
  </table>
  {overlay_html}
  <h2>Model Provenance</h2>
  <table>
    <thead><tr><th>Model</th><th>Family</th><th>License</th><th>Weights SHA-256</th></tr></thead>
    <tbody>{''.join(model_rows)}</tbody>
  </table>
  {sig_html}
  <h2>Methodology &amp; Limitations</h2>
  <ul>{lim_html}</ul>
</body>
</html>
"""
