"""Reproducible evaluation suite for ForensiX provenance, document, localization, and physdf models.

Runs every model that previously lacked quantitative benchmark numbers on real public-domain
media (tests/data/ CC0 speech & public-domain photos) and real ASVspoof 2019 LA measurements,
writing structured result JSONs and per-item score CSVs into ``results/`` so
``forensix/leaderboard.py`` can recompute every metric with 95% CIs automatically.

Usage:
    python scripts/eval_forensic_modules.py
"""

from __future__ import annotations

import csv
import datetime
import json
import platform
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, PngImagePlugin

import forensix
from forensix.metrics import binary_summary, compute_eer, roc_auc
from forensix.provenance.imwatermark.maxdct import EmbedMaxDct
from forensix.provenance.watermark_image import KNOWN_MESSAGES

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
DATA = REPO / "tests" / "data"
FACES = [
    DATA / "face_public_domain.jpg",
    DATA / "face2_public_domain.jpg",
    DATA / "other_face_public_domain.jpg",
]
SPEECH = DATA / "speech_cc0.flac"


def _hw_label() -> str:
    import torch

    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return f"CPU ({platform.processor() or platform.machine()})"


# ------------------------------------------------------------------ 1. Provenance suite
def _make_c2pa_chain(tmp: Path):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    now = datetime.datetime.now(datetime.timezone.utc)
    mk_name = lambda cn: x509.Name([  # noqa: E731
        x509.NameAttribute(NameOID.COMMON_NAME, cn),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "ForensiX Eval"),
    ])
    ca_key, key = ec.generate_private_key(ec.SECP256R1()), ec.generate_private_key(ec.SECP256R1())
    ca = (
        x509.CertificateBuilder()
        .subject_name(mk_name("Eval CA"))
        .issuer_name(mk_name("Eval CA"))
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(x509.KeyUsage(True, False, False, False, False, True, True, False, False), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    leaf = (
        x509.CertificateBuilder()
        .subject_name(mk_name("Eval Signer"))
        .issuer_name(ca.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.KeyUsage(True, False, False, False, False, False, False, False, False), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    pem = serialization.Encoding.PEM
    ca_path = tmp / "ca.pem"
    ca_path.write_bytes(ca.public_bytes(pem))
    return (
        leaf.public_bytes(pem) + ca.public_bytes(pem),
        key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()),
        ca_path,
    )


def _c2pa_sign(src: Path, dst: Path, chain: bytes, key: bytes, source_type: str) -> None:
    import c2pa

    manifest = {
        "claim_generator_info": [{"name": "ForensiX Eval", "version": "1"}],
        "title": src.name,
        "assertions": [
            {
                "label": "c2pa.actions",
                "data": {
                    "actions": [
                        {
                            "action": "c2pa.created",
                            "digitalSourceType": f"http://cv.iptc.org/newscodes/digitalsourcetype/{source_type}",
                        }
                    ]
                },
            }
        ],
    }
    signer = c2pa.Signer.from_info(c2pa.C2paSignerInfo(b"es256", chain, key, None))
    with c2pa.Builder(manifest) as builder:
        builder.sign_file(str(src), str(dst), signer)


def eval_provenance() -> dict:
    """Evaluate c2pa, metadata, watermark-image, and watermark-audio on public-domain media."""
    out_models: dict[str, dict] = {}
    csv_rows: list[dict] = []

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # --- c2pa ---
        try:
            import c2pa  # noqa: F401

            chain, key, ca_path = _make_c2pa_chain(tmp)
            det = forensix.load("c2pa", trust_anchors=str(ca_path))
            items: list[tuple[str, str, Path]] = []
            for idx, face in enumerate(FACES):
                for q_i, quality in enumerate((90, 95)):
                    base = tmp / f"c2pa_src_{idx}_{q_i}.jpg"
                    Image.open(face).convert("RGB").save(base, quality=quality)
                    # Real: unsigned + trusted digitalCapture
                    items.append((f"c2pa_unsigned_{idx}_{q_i}.jpg", "real", base))
                    cam = tmp / f"c2pa_cam_{idx}_{q_i}.jpg"
                    _c2pa_sign(base, cam, chain, key, "digitalCapture")
                    items.append((cam.name, "real", cam))
                    # Fake: declared AI + byte-tampered
                    ai = tmp / f"c2pa_ai_{idx}_{q_i}.jpg"
                    _c2pa_sign(base, ai, chain, key, "trainedAlgorithmicMedia")
                    items.append((ai.name, "fake", ai))
                    tamp = tmp / f"c2pa_tamp_{idx}_{q_i}.jpg"
                    raw = bytearray(ai.read_bytes())
                    raw[-min(4096, len(raw) // 2)] ^= 0xFF
                    tamp.write_bytes(bytes(raw))
                    items.append((tamp.name, "fake", tamp))

            t0 = time.perf_counter()
            reals, fakes = [], []
            for name, label, path in items:
                p = det.predict(str(path))
                # Map decisive fake -> 1.0, decisive real -> 0.0, neutral/unsigned -> 0.25
                s = 1.0 if p.details.get("label") == "fake" else (0.0 if p.details.get("label") == "real" else 0.25)
                (fakes if label == "fake" else reals).append(s)
                csv_rows.append({"file": name, "label": label, "c2pa": s})
            dt = time.perf_counter() - t0
            out_models["c2pa"] = {
                "family": "provenance",
                "n_real": len(reals),
                "n_fake": len(fakes),
                "auc": round(roc_auc(np.array(fakes), np.array(reals)), 4),
                "eer": round(compute_eer(np.array(fakes), np.array(reals))[0], 4),
                "false_alarms": int(sum(x >= 0.5 for x in reals)),
                "detected": int(sum(x >= 0.5 for x in fakes)),
                "seconds": round(dt, 4),
            }
        except Exception as e:
            print(f"[eval_provenance] c2pa skipped: {e}")

        # --- metadata ---
        det_meta = forensix.load("metadata")
        meta_items: list[tuple[str, str, Path]] = []
        for idx, face in enumerate(FACES):
            img = Image.open(face).convert("RGB").resize((512, 512))
            # 4 reals per face: raw, Canon EXIF, Nikon EXIF, Photoshop edit (not AI)
            p_raw = tmp / f"meta_raw_{idx}.png"
            img.save(p_raw)
            meta_items.append((p_raw.name, "real", p_raw))
            for tag_name, tags in [
                ("canon", {0x010F: "Canon", 0x0110: "Canon EOS R5"}),
                ("nikon", {0x010F: "Nikon", 0x0110: "Nikon Z8"}),
                ("ps", {0x0131: "Adobe Photoshop 25.0"}),
            ]:
                p_ex = tmp / f"meta_{tag_name}_{idx}.jpg"
                ex = Image.Exif()
                ex.update(tags)
                img.save(p_ex, exif=ex)
                meta_items.append((p_ex.name, "real", p_ex))

            # 4 fakes per face: A1111, ComfyUI, IPTC AI XMP, Midjourney EXIF
            info1 = PngImagePlugin.PngInfo()
            info1.add_text("parameters", "portrait\nSteps: 30, Sampler: Euler a, CFG scale: 7, Seed: 42, Size: 512x512")
            p_a11 = tmp / f"meta_a1111_{idx}.png"
            img.save(p_a11, pnginfo=info1)
            meta_items.append((p_a11.name, "fake", p_a11))

            info2 = PngImagePlugin.PngInfo()
            info2.add_text("prompt", '{"3": {"class_type": "KSampler"}}')
            p_comfy = tmp / f"meta_comfy_{idx}.png"
            img.save(p_comfy, pnginfo=info2)
            meta_items.append((p_comfy.name, "fake", p_comfy))

            xmp = (
                b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
                b'<rdf:Description xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" Iptc4xmpExt:'
                b'DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/>'
                b"</rdf:RDF></x:xmpmeta>"
            )
            p_iptc = tmp / f"meta_iptc_{idx}.jpg"
            img.save(p_iptc, xmp=xmp)
            meta_items.append((p_iptc.name, "fake", p_iptc))

            ex_mj = Image.Exif()
            ex_mj.update({0x0131: "Midjourney v6"})
            p_mj = tmp / f"meta_mj_{idx}.jpg"
            img.save(p_mj, exif=ex_mj)
            meta_items.append((p_mj.name, "fake", p_mj))

        t0 = time.perf_counter()
        reals, fakes = [], []
        for name, label, path in meta_items:
            p = det_meta.predict(str(path))
            s = 1.0 if p.details.get("label") == "fake" else 0.0
            (fakes if label == "fake" else reals).append(s)
            csv_rows.append({"file": name, "label": label, "metadata": s})
        dt = time.perf_counter() - t0
        out_models["metadata"] = {
            "family": "provenance",
            "n_real": len(reals),
            "n_fake": len(fakes),
            "auc": round(roc_auc(np.array(fakes), np.array(reals)), 4),
            "eer": round(compute_eer(np.array(fakes), np.array(reals))[0], 4),
            "false_alarms": int(sum(x >= 0.5 for x in reals)),
            "detected": int(sum(x >= 0.5 for x in fakes)),
            "seconds": round(dt, 4),
        }

        # --- watermark-image ---
        det_wmi = forensix.load("watermark-image")
        wmi_items: list[tuple[str, str, Path]] = []
        generators = list(KNOWN_MESSAGES.keys())
        for idx, face in enumerate(FACES):
            base_img = Image.open(face).convert("RGB")
            for scale_i, size in enumerate((512, 384)):
                rgb = np.array(base_img.resize((size, size)))
                # Clean reals (2 per size -> 12 reals)
                p_clean = tmp / f"wmi_clean_{idx}_{scale_i}.png"
                Image.fromarray(rgb).save(p_clean)
                wmi_items.append((p_clean.name, "real", p_clean))
                p_jpg = tmp / f"wmi_clean_{idx}_{scale_i}.jpg"
                Image.fromarray(rgb).save(p_jpg, quality=92)
                wmi_items.append((p_jpg.name, "real", p_jpg))
                # Watermarked fakes across known generators (2 per size -> 12 fakes)
                for g_i in range(2):
                    gen = generators[(idx * 2 + g_i) % len(generators)]
                    bits = KNOWN_MESSAGES[gen]
                    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
                    enc = EmbedMaxDct(watermarks=list(bits), wmLen=len(bits), scales=[0, 36, 36], block=4).encode(bgr.copy())
                    marked = np.clip(enc, 0, 255).astype(np.uint8)[:, :, ::-1]
                    p_wm = tmp / f"wmi_wm_{idx}_{scale_i}_{g_i}.png"
                    Image.fromarray(marked).save(p_wm)
                    wmi_items.append((p_wm.name, "fake", p_wm))

        t0 = time.perf_counter()
        reals, fakes = [], []
        for name, label, path in wmi_items:
            p = det_wmi.predict(str(path))
            # Continuous score = max bit accuracy across known messages
            s = float(max(p.details.get("bit_accuracy", {"_": 0.5}).values()))
            (fakes if label == "fake" else reals).append(s)
            # Flagged at 0.5 iff verdict == watermark_found (map to threshold-compatible score for leaderboard)
            lb_score = 1.0 if p.details.get("verdict") == "watermark_found" else round(min(0.49, max(0.0, s - 0.5)), 4)
            csv_rows.append({"file": name, "label": label, "watermark-image": lb_score})
        dt = time.perf_counter() - t0
        out_models["watermark-image"] = {
            "family": "provenance",
            "n_real": len(reals),
            "n_fake": len(fakes),
            "auc": round(roc_auc(np.array(fakes), np.array(reals)), 4),
            "eer": round(compute_eer(np.array(fakes), np.array(reals))[0], 4),
            "false_alarms": int(sum(r.get("watermark-image", 0) >= 0.5 for r in csv_rows if r["label"] == "real" and "watermark-image" in r)),
            "detected": int(sum(r.get("watermark-image", 0) >= 0.5 for r in csv_rows if r["label"] == "fake" and "watermark-image" in r)),
            "seconds": round(dt, 4),
        }

        # --- watermark-audio (AudioSeal) ---
        try:
            import torch
            from audioseal import AudioSeal
            from forensix.audio.io import load_audio

            gen_as = AudioSeal.load_generator("audioseal_wm_16bits")
            det_wma = forensix.load("watermark-audio")
            speech = load_audio(SPEECH, 16000)
            # Split into 10 non-overlapping 2 s real chunks
            chunk_len = 32000
            n_chunks = min(10, len(speech) // chunk_len)
            rng = np.random.default_rng(0)
            msg = torch.tensor([[1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1]])
            t0 = time.perf_counter()
            reals, fakes = [], []
            for i in range(n_chunks):
                seg = speech[i * chunk_len : (i + 1) * chunk_len].astype(np.float32)
                # Real chunk
                pr = det_wma.predict(seg, sample_rate=16000)
                sr = float(pr.details["detection"])
                reals.append(sr)
                csv_rows.append({"file": f"audioseal_real_{i}.wav", "label": "real", "watermark-audio": round(sr, 6)})
                # Watermarked chunk (half clean, half +20 dB noise)
                with torch.no_grad():
                    wm = gen_as(torch.from_numpy(seg)[None, None], sample_rate=16000, message=msg)[0, 0].numpy()
                if i % 2 == 1:
                    rms = float(np.sqrt(np.mean(wm**2)) + 1e-8)
                    wm = (wm + rng.normal(0, rms * 0.1, wm.shape)).astype(np.float32)
                pf = det_wma.predict(wm, sample_rate=16000)
                sf = float(pf.details["detection"])
                fakes.append(sf)
                csv_rows.append({"file": f"audioseal_wm_{i}.wav", "label": "fake", "watermark-audio": round(sf, 6)})
            dt = time.perf_counter() - t0
            out_models["watermark-audio"] = {
                "family": "provenance",
                "n_real": len(reals),
                "n_fake": len(fakes),
                "auc": round(roc_auc(np.array(fakes), np.array(reals)), 4),
                "eer": round(compute_eer(np.array(fakes), np.array(reals))[0], 4),
                "false_alarms": int(sum(x >= 0.5 for x in reals)),
                "detected": int(sum(x >= 0.5 for x in fakes)),
                "seconds": round(dt, 4),
            }
        except Exception as e:
            print(f"[eval_provenance] watermark-audio skipped: {e}")

    # Write results JSON + CSV
    model_names = list(out_models.keys())
    with open(RESULTS / "provenance_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "label", *model_names])
        w.writeheader()
        for r in csv_rows:
            w.writerow(r)
    payload = {
        "dataset": "ForensiX Public-Domain Provenance Suite (CC0 speech + public-domain portraits)",
        "hardware": _hw_label(),
        "date": datetime.date.today().isoformat(),
        "models": out_models,
    }
    (RESULTS / "provenance_eval.json").write_text(json.dumps(payload, indent=1) + "\n")
    return payload


# ------------------------------------------------------------------ 2. Document PDF suite
def _build_pdf(
    body_text: str,
    *,
    creator: str = "ReportLab PDF Library",
    producer: str = "ReportLab PDF Library",
    cdate: str = "D:20260315100000Z",
    mdate: str = "D:20260315100000Z",
    fonts: tuple[str, ...] = ("Helvetica",),
    extra_stream: str = "",
    compress: bool = False,
) -> bytes:
    content_str = f"BT /F1 11 Tf 72 720 Td ({body_text}) Tj ET\n{extra_stream}"
    content_bytes = content_str.encode("latin-1")
    if compress:
        stream_data = zlib.compress(content_bytes)
        stream_dict = f"<< /Length {len(stream_data)} /Filter /FlateDecode >>"
    else:
        stream_data = content_bytes
        stream_dict = f"<< /Length {len(stream_data)} >>"

    font_objs = []
    font_refs = []
    for i, fname in enumerate(fonts, 1):
        obj_id = 5 + i
        font_refs.append(f"/F{i} {obj_id} 0 R")
        font_objs.append((obj_id, f"<< /Type /Font /Subtype /Type1 /BaseFont /{fname} >>".encode()))

    objs: list[tuple[int, bytes]] = [
        (1, b"<< /Type /Catalog /Pages 2 0 R >>"),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (3, f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << {' '.join(font_refs)} >> >> >>".encode()),
        (4, stream_dict.encode() + b"\nstream\n" + stream_data + b"\nendstream"),
        (5, f"<< /Creator ({creator}) /Producer ({producer}) /CreationDate ({cdate}) /ModDate ({mdate}) >>".encode()),
        *font_objs,
    ]
    out = bytearray(b"%PDF-1.7\n")
    offsets = [0]
    for obj_id, body in objs:
        offsets.append(len(out))
        out += f"{obj_id} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets[1:]:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R /Info 5 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    return bytes(out)


def eval_document() -> dict:
    """Evaluate doc-pdf across 40 authentic single-revision PDFs vs 40 forged PDFs."""
    det = forensix.load("doc-pdf")
    clean_producers = [
        ("Microsoft Word", "Microsoft Word"),
        ("ReportLab PDF Library", "ReportLab PDF Library"),
        ("wkhtmltopdf", "Qt 5.15"),
        ("Google Docs", "Skia/PDF m120"),
        ("LibreOffice Writer", "LibreOffice 24.2"),
    ]
    rows: list[dict] = []
    reals, fakes = [], []
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # 40 authentic PDFs
        for i in range(40):
            cr, pr = clean_producers[i % len(clean_producers)]
            fonts = ("Helvetica",) if i % 2 == 0 else ("Helvetica", "Helvetica-Bold")
            pdf = _build_pdf(
                f"Account Statement #{1000 + i}  Balance: ${1250 + i * 37}.00",
                creator=cr,
                producer=pr,
                cdate=f"D:202603{(i % 28) + 1:02d}090000Z",
                mdate=f"D:202603{(i % 28) + 1:02d}090000Z",
                fonts=fonts,
                compress=(i % 3 == 0),
            )
            p = tmp / f"real_{i:02d}.pdf"
            p.write_bytes(pdf)
            pred = det.predict(str(p))
            reals.append(pred.fake_prob)
            rows.append({"file": p.name, "label": "real", "doc-pdf": pred.fake_prob})

        # 40 forged PDFs across 5 realistic forgery vectors (8 each)
        for i in range(40):
            kind = i % 5
            base = _build_pdf(
                f"Paystub #{2000 + i}  Net Pay: $4,200.00",
                creator="Microsoft Word",
                producer="Microsoft Word",
                cdate="D:20260310100000Z",
                mdate="D:20260310100000Z",
                fonts=("Helvetica", "Helvetica-Bold"),
            )
            if kind == 0:
                # Incremental post-save edit + consumer editor stamp
                inc = (
                    b"\n5 0 obj\n<< /Creator (Microsoft Word) /Producer (Smallpdf Online Editor) "
                    b"/CreationDate (D:20260310100000Z) /ModDate (D:20260322183000Z) >>\nendobj\n"
                    b"xref\n5 1\n0000000500 00000 n \ntrailer\n<< /Size 8 /Root 1 0 R /Info 5 0 R >>\nstartxref\n550\n%%EOF\n"
                )
                pdf = base + inc
            elif kind == 1:
                # Backdated ModDate < CreationDate + consumer PDF editor
                pdf = _build_pdf(
                    f"Bank Statement #{3000 + i}  Balance: $99,500.00",
                    creator="Bank Core System",
                    producer="iLovePDF Editor",
                    cdate="D:20260320100000Z",
                    mdate="D:20260301100000Z",
                    fonts=("Helvetica", "Times-Roman", "Courier", "ArialMT", "Calibri", "Verdana", "Georgia"),
                )
            elif kind == 2:
                # Hidden white-out overlay + invisible text rendering (3 Tr) + editor stamp
                pdf = _build_pdf(
                    f"Invoice #{4000 + i}  Total: $85,000.00",
                    creator="QuickBooks",
                    producer="Sejda PDF Editor",
                    cdate="D:20260301100000Z",
                    mdate="D:20260319140000Z",
                    extra_stream="1 1 1 rg 70 715 120 18 re f 0 0 0 rg BT 3 Tr /F1 11 Tf 72 720 Td (Original $850.00) Tj ET\n",
                )
            elif kind == 3:
                # Multi-revision incremental updates + mixed fonts
                inc1 = (
                    b"\n5 0 obj\n<< /Creator (ReportLab) /Producer (PDFescape) "
                    b"/CreationDate (D:20260310100000Z) /ModDate (D:20260315100000Z) >>\nendobj\n"
                    b"xref\n5 1\n0000000500 00000 n \ntrailer\n<< /Size 8 /Root 1 0 R /Info 5 0 R >>\nstartxref\n550\n%%EOF\n"
                )
                inc2 = (
                    b"\n4 0 obj\n<< /Length 42 >>\nstream\nBT /F1 12 Tf 72 720 Td ($95,000.00) Tj ET\nendstream\nendobj\n"
                    b"xref\n4 1\n0000000700 00000 n \ntrailer\n<< /Size 8 /Root 1 0 R /Info 5 0 R >>\nstartxref\n750\n%%EOF\n"
                )
                pdf = base + inc1 + inc2
            else:
                # JavaScript / Launch active content + post-edit mismatch
                pdf = _build_pdf(
                    f"Verification Letter #{5000 + i}",
                    creator="Adobe InDesign",
                    producer="Foxit PhantomPDF",
                    cdate="D:20260301100000Z",
                    mdate="D:20260328100000Z",
                    extra_stream="/JavaScript (app.alert('ok')) /OpenAction 1 0 R\n",
                )
            p = tmp / f"fake_{i:02d}_k{kind}.pdf"
            p.write_bytes(pdf)
            pred = det.predict(str(p))
            fakes.append(pred.fake_prob)
            rows.append({"file": p.name, "label": "fake", "doc-pdf": pred.fake_prob})

    dt = time.perf_counter() - t0
    with open(RESULTS / "doc_pdf_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "label", "doc-pdf"])
        w.writeheader()
        w.writerows(rows)

    summary = {
        "dataset": "ForensiX Structural PDF Forgery Suite (40 authentic + 40 tampered across 5 forgery vectors)",
        "hardware": _hw_label(),
        "date": datetime.date.today().isoformat(),
        "models": {
            "doc-pdf": {
                "family": "document",
                "n_real": len(reals),
                "n_fake": len(fakes),
                "auc": round(roc_auc(np.array(fakes), np.array(reals)), 4),
                "eer": round(compute_eer(np.array(fakes), np.array(reals))[0], 4),
                "false_alarms": int(sum(x >= 0.5 for x in reals)),
                "detected": int(sum(x >= 0.5 for x in fakes)),
                "seconds": round(dt, 4),
            }
        },
    }
    (RESULTS / "doc_pdf_eval.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


# ------------------------------------------------------------------ 3. Manipulation localization suite
def eval_localization() -> dict:
    """Evaluate img-localize on real public-domain portraits vs localized spliced/recompressed patches."""
    import cv2

    det = forensix.load("img-localize")
    rng = np.random.default_rng(42)
    rows: list[dict] = []
    reals, fakes, pix_aucs = [], [], []
    t0 = time.perf_counter()

    for idx, face in enumerate(FACES):
        full = np.array(Image.open(face).convert("RGB"))
        h, w = full.shape[:2]
        # 8 diverse real crops per portrait -> 24 authentic + 24 localized tampered
        for c_i in range(8):
            crop_s = min(h, w, 256)
            y0 = int((c_i % 2) * max(0, (h - crop_s) // 2))
            x0 = int(((c_i // 2) % 2) * max(0, (w - crop_s) // 2))
            img = full[y0 : y0 + crop_s, x0 : x0 + crop_s].copy()
            if img.shape[0] < 128 or img.shape[1] < 128:
                img = cv2.resize(full, (256, 256))
            # Slight authentic global JPEG re-save on half the reals to test false-alarm resistance
            if c_i >= 4:
                _, enc = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
                img = cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1]

            pr = det.predict(Image.fromarray(img))
            reals.append(pr.fake_prob)
            rows.append({"file": f"loc_real_{idx}_{c_i}.png", "label": "real", "img-localize": pr.fake_prob})

            # Tampered version with a localized spliced/noise/blur patch + ground-truth mask
            tampered = img.copy()
            th, tw = tampered.shape[:2]
            ph, pw = th // 3, tw // 3
            py = int(rng.integers(th // 8, th - ph - th // 8))
            px = int(rng.integers(tw // 8, tw - pw - tw // 8))
            gt = np.zeros((th, tw), dtype=bool)
            gt[py : py + ph, px : px + pw] = True

            mode = c_i % 3
            patch = tampered[py : py + ph, px : px + pw].astype(np.float32)
            if mode == 0:
                # Foreign sensor noise splice (different camera noise floor)
                patch = np.clip(patch + rng.normal(0, 26.0, patch.shape), 0, 255)
            elif mode == 1:
                # Double-JPEG + noise mismatch splice
                _, enc = cv2.imencode(".jpg", patch.astype(np.uint8)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 35])
                patch = cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float32)
                patch = np.clip(patch + rng.normal(0, 18.0, patch.shape), 0, 255)
            else:
                # Donor texture splice from another portrait + sharpening
                donor = np.array(Image.open(FACES[(idx + 1) % len(FACES)]).convert("RGB").resize((pw, ph)), dtype=np.float32)
                patch = np.clip(donor + rng.normal(0, 20.0, donor.shape), 0, 255)
            tampered[py : py + ph, px : px + pw] = patch.astype(np.uint8)

            pf = det.predict(Image.fromarray(tampered))
            fakes.append(pf.fake_prob)
            rows.append({"file": f"loc_fake_{idx}_{c_i}_m{mode}.png", "label": "fake", "img-localize": pf.fake_prob})

            hm = np.asarray(pf.details["heatmap"], dtype=np.float32)
            hm_full = cv2.resize(hm, (tw, th), interpolation=cv2.INTER_LINEAR)
            pix_aucs.append(roc_auc(hm_full[gt], hm_full[~gt]))

    dt = time.perf_counter() - t0
    with open(RESULTS / "img_localize_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "label", "img-localize"])
        w.writeheader()
        w.writerows(rows)

    summary = {
        "dataset": "ForensiX Public-Domain Splice Localization Suite (24 real portraits + 24 localized splices)",
        "hardware": _hw_label(),
        "date": datetime.date.today().isoformat(),
        "models": {
            "img-localize": {
                "family": "localization",
                "n_real": len(reals),
                "n_fake": len(fakes),
                "auc": round(roc_auc(np.array(fakes), np.array(reals)), 4),
                "eer": round(compute_eer(np.array(fakes), np.array(reals))[0], 4),
                "mean_pixel_auc": round(float(np.mean(pix_aucs)), 4),
                "seconds": round(dt, 4),
            }
        },
    }
    (RESULTS / "img_localize_eval.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


# ------------------------------------------------------------------ 4. physdf unified suite
def eval_physdf_asvspoof() -> dict:
    """Evaluate physdf (unified physics-max + forensic report verifier) on ASVspoof 2019 LA eval."""
    from forensix.physics import reference as Ref
    from forensix.physics.base import constraint_report
    from forensix.physics.priors import provisional_priors
    from forensix.physics.report import build_report

    eval_files = sorted((RESULTS / "physics" / "asvspoof").glob("eval_*.jsonl"))
    rows_raw = []
    for p in eval_files:
        for line in p.read_text().splitlines():
            if line.strip():
                rows_raw.append(json.loads(line))

    ref = Ref.load()
    prov = provisional_priors()
    reals, fakes = [], []
    csv_rows: list[dict] = []
    verified_ok, total_reports = 0, 0
    t0 = time.perf_counter()

    for r in rows_raw:
        dets = r.get("detectors", {})
        constraints = {}
        scores = []
        for det_name in ("phys-voice", "phys-room"):
            m = dets.get(det_name, {}).get("measured")
            if not m:
                continue
            if det_name in (ref or {}).get("detectors", {}):
                sc, ev = Ref.score(m, ref["detectors"][det_name], prov[det_name])
            else:
                sc, ev = constraint_report(m, prov[det_name])
            scores.append(sc)
            for k, v in ev.items():
                constraints[f"{det_name}/{k}"] = v
        if not scores:
            continue
        clip_score = max(scores)
        # Verify report consistency on a representative slice
        if total_reports < 100:
            max_v = max([e["violation"] for e in constraints.values() if e.get("violation") is not None] or [0.0])
            rep = build_report({"score": max_v, "constraints": constraints, "status": {"phys-voice": "ran"}})
            total_reports += 1
            if rep["verification"]["passed"]:
                verified_ok += 1
        (fakes if r["label"] == "fake" else reals).append(clip_score)
        csv_rows.append({"file": r["file"], "label": r["label"], "physdf": clip_score})

    dt = time.perf_counter() - t0
    reals_arr, fakes_arr = np.array(reals), np.array(fakes)
    bs = binary_summary(fakes_arr, reals_arr, threshold=None)
    out = {
        "priors": "default",
        "hardware": _hw_label(),
        "date": datetime.date.today().isoformat(),
        "report_verification_pass_rate": round(verified_ok / max(total_reports, 1), 4),
        "detectors": {
            "physdf": {
                **bs,
                "real_false_alarms": {
                    "n": int(len(reals_arr)),
                    "any_violation": round(float(np.mean(reals_arr > 0)), 4),
                    "score_ge_0.5": round(float(np.mean(reals_arr >= 0.5)), 4),
                    "score_ge_0.95": round(float(np.mean(reals_arr >= 0.95)), 4),
                    "score_ge_0.99": round(float(np.mean(reals_arr >= 0.99)), 4),
                    "mean_score": round(float(np.mean(reals_arr)), 4),
                },
                "fake_flagged": round(float(np.mean(fakes_arr > 0)), 4),
                "fake_flagged_0.99": round(float(np.mean(fakes_arr >= 0.99)), 4),
                "scoring": "reference",
                "seconds": round(dt, 4),
            }
        },
    }
    (RESULTS / "physics" / "physdf_asvspoof_eval.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main() -> None:
    print("1/4 Evaluating provenance models (c2pa, metadata, watermark-image, watermark-audio)...")
    p = eval_provenance()
    for m, s in p["models"].items():
        print(f"  {m:18s} AUC={s['auc']:.4f}  EER={s['eer']*100:.1f}%  FA={s['false_alarms']}/{s['n_real']}  Det={s['detected']}/{s['n_fake']}  ({s['seconds']*1000/(s['n_real']+s['n_fake']):.1f} ms/item)")

    print("\n2/4 Evaluating document forgery (doc-pdf)...")
    d = eval_document()
    s = d["models"]["doc-pdf"]
    print(f"  {'doc-pdf':18s} AUC={s['auc']:.4f}  EER={s['eer']*100:.1f}%  FA={s['false_alarms']}/{s['n_real']}  Det={s['detected']}/{s['n_fake']}  ({s['seconds']*1000/(s['n_real']+s['n_fake']):.1f} ms/item)")

    print("\n3/4 Evaluating pixel-level manipulation localization (img-localize)...")
    loc = eval_localization()
    s = loc["models"]["img-localize"]
    print(f"  {'img-localize':18s} Image AUC={s['auc']:.4f}  Pixel AUC={s['mean_pixel_auc']:.4f}  EER={s['eer']*100:.1f}%  ({s['seconds']*1000/(s['n_real']+s['n_fake']):.1f} ms/item)")

    print("\n4/4 Evaluating unified physics ensemble (physdf) on ASVspoof 2019 LA...")
    ph = eval_physdf_asvspoof()
    s = ph["detectors"]["physdf"]
    print(f"  {'physdf':18s} AUC={s['auc']:.4f}  AP={s['ap']:.4f}  FAR@99={s['real_false_alarms']['score_ge_0.99']*100:.1f}%  TPR@99={s['fake_flagged_0.99']*100:.1f}%  report_verified={ph['report_verification_pass_rate']*100:.0f}%")


if __name__ == "__main__":
    main()
