"""Export ForensiX models to ONNX for 100% local browser & edge inference.

Exports lightweight, commercially clean ForensiX models into self-contained ONNX
files (with exact preprocessing metadata in ``models.json``) and verifies numerical
parity against PyTorch using ONNX Runtime:

- ``aasist-l``   (~350 KB, 85K params, 1.4% EER on ASVspoof 2019 LA) — audio
- ``aasist``     (~1.2 MB, 297K params, 1.6% EER on ASVspoof 2019 LA) — audio
- ``safe``       (~5.8 MB, 1.4M params, DWT diagonal wavelet ResNet) — image
- ``commfor-224``(~86 MB, 22M params, ViT-S/16 on 2.7M modern AI images) — image / video
- ``commfor``    (~87 MB, 384x384 ViT-S/16) — image / video
- ``ecapa``      (~25 MB, ECAPA-TDNN voice identity encoder) — voice identity

Usage:
    # Export the recommended browser bundle directly into the extension
    python -m forensix.export --bundle extension/models

    # Export specific models and vendor onnxruntime-web locally for offline MV3 use
    python -m forensix.export --models aasist-l safe commfor-224 --out extension/models --fetch-ort extension/vendor/ort
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import forensix
from forensix.registry import get_spec

EXPORTABLE: dict[str, dict[str, Any]] = {
    "aasist-l": {
        "modality": "audio",
        "input_name": "waveform",
        "output_name": "fake_prob",
        "input_shape": [1, 64600],
        "sample_rate": 16000,
        "window_samples": 64600,
        "threshold": 0.5,
        "unsure_band": [0.35, 0.65],
        "description": "Lightweight AASIST-L (85K params, 1.4% EER on ASVspoof 2019 LA).",
    },
    "aasist": {
        "modality": "audio",
        "input_name": "waveform",
        "output_name": "fake_prob",
        "input_shape": [1, 64600],
        "sample_rate": 16000,
        "window_samples": 64600,
        "threshold": 0.5,
        "unsure_band": [0.35, 0.65],
        "description": "AASIST spectro-temporal graph attention (297K params, 1.6% EER on ASVspoof 2019 LA).",
    },
    "safe": {
        "modality": "image",
        "input_name": "image",
        "output_name": "fake_prob",
        "input_shape": [1, 3, 256, 256],
        "preprocess": {"mode": "center_crop", "size": 256, "normalize": None},
        "threshold": 0.5,
        "unsure_band": [0.35, 0.65],
        "description": "SAFE (1.4M params): diagonal wavelet high-frequency ResNet on 256x256 center crop.",
    },
    "commfor-224": {
        "modality": "image",
        "input_name": "image",
        "output_name": "fake_prob",
        "input_shape": [1, 3, 224, 224],
        "preprocess": {
            "mode": "resize_short_center_crop",
            "resize_short": 256,
            "size": 224,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "threshold": 0.5,
        "unsure_band": [0.35, 0.65],
        "description": "Community Forensics ViT-S/16 (224x224) trained on 2.7M images from ~4,800 generators.",
    },
    "commfor": {
        "modality": "image",
        "input_name": "image",
        "output_name": "fake_prob",
        "input_shape": [1, 3, 384, 384],
        "preprocess": {
            "mode": "resize_short_center_crop",
            "resize_short": 440,
            "size": 384,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "threshold": 0.5,
        "unsure_band": [0.35, 0.65],
        "description": "Community Forensics ViT-S/16 (384x384) trained on 2.7M images from ~4,800 generators.",
    },
    "ecapa": {
        "modality": "voice-id",
        "input_name": "feats",
        "output_name": "embedding",
        "input_shape": [1, 300, 80],
        "description": "ECAPA-TDNN speaker embedding encoder (192-d) for per-person voice verification.",
    },
    "yunet": {
        "modality": "face-detect",
        "input_name": "input",
        "output_name": "cls_8",
        "input_shape": [1, 3, 640, 640],
        "description": "OpenCV Zoo YuNet 5-point face detector (232 KB ONNX) for per-person face shields.",
    },
    "sface": {
        "modality": "face-id",
        "input_name": "data",
        "output_name": "fc1",
        "input_shape": [1, 3, 112, 112],
        "description": "OpenCV Zoo SFace 128-d face recognition encoder (38.7 MB ONNX) for per-person face shields.",
    },
}

DEFAULT_BUNDLE = ("aasist-l", "safe", "commfor-224")
IDENTITY_BUNDLE = ("yunet", "sface", "ecapa")

ORT_VERSION = "1.20.1"
ORT_CDN_BASE = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/"
ORT_FILES = (
    "ort.min.js",
    "ort-wasm-simd-threaded.wasm",
    "ort-wasm-simd-threaded.mjs",
)


class _AASISTExportWrapper(nn.Module):
    def __init__(self, network: nn.Module):
        super().__init__()
        self.network = network

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        _, logits = self.network(waveform)
        return logits.softmax(dim=-1)[:, 0]


class _SAFEExportWrapper(nn.Module):
    """ONNX-clean wrapper for SAFENet with fixed bior1.3 HH filter buffer (no runtime pywt call)."""

    def __init__(self, network: nn.Module):
        super().__init__()
        import pywt

        self.network = network
        hi = torch.tensor(pywt.Wavelet("bior1.3").dec_hi[::-1], dtype=torch.float32)
        self.register_buffer("hi_row", hi.view(1, 1, 1, -1).repeat(3, 1, 1, 1))
        self.register_buffer("hi_col", hi.view(1, 1, -1, 1).repeat(3, 1, 1, 1))
        # Exact symmetric padding indices for fixed 256x256 input with 6-tap bior1.3 filter
        # out = (256 + 6 - 1) // 2 = 130, p = 2*(130-1) - 256 + 6 = 8 -> pad left=4, right=4
        n = 256
        idx = torch.arange(-4, n + 4, dtype=torch.long) % (2 * n)
        idx = torch.where(idx >= n, 2 * n - 1 - idx, idx)
        self.register_buffer("pad_idx", idx)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = image.index_select(3, self.pad_idx)
        x = F.conv2d(x, self.hi_row, stride=(1, 2), groups=3)
        x = x.index_select(2, self.pad_idx)
        x = F.conv2d(x, self.hi_col, stride=(2, 1), groups=3)
        x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False, antialias=False)
        net = self.network
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        x = net.layer2(net.layer1(x))
        logits = net.fc1(torch.flatten(net.avgpool(x), 1))
        return logits.softmax(dim=-1)[:, 1]


class _CommForExportWrapper(nn.Module):
    def __init__(self, network: nn.Module):
        super().__init__()
        self.network = network

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.network(image).sigmoid().reshape(-1)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_onnx(onnx_path: Path, wrapper: nn.Module, dummy: torch.Tensor,
                 input_name: str, output_name: str, atol: float = 1e-3) -> float:
    import onnxruntime as ort

    with torch.no_grad():
        pt_out = wrapper(dummy).cpu().numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run([output_name], {input_name: dummy.cpu().numpy()})[0]
    diff = float(np.max(np.abs(pt_out - ort_out)))
    if diff > atol:
        raise RuntimeError(f"ONNX parity check failed for {onnx_path.name}: max_abs_diff={diff:.6f} > {atol}")
    return diff


def export_model(name: str, out_dir: str | Path, opset: int = 17, verify: bool = True) -> dict[str, Any]:
    """Export one supported ForensiX model to ONNX and return its manifest entry."""
    if name not in EXPORTABLE:
        raise ValueError(f"Unsupported export model {name!r}. Supported: {', '.join(EXPORTABLE)}")

    try:
        import onnx  # noqa: F401
    except ImportError:
        raise ImportError("ONNX export requires the onnx package: pip install onnx") from None

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    meta = dict(EXPORTABLE[name])
    target = out_path / f"{name}.onnx"

    if name == "ecapa":
        from forensix.identity.anomaly import export_ecapa_onnx

        export_ecapa_onnx(target)
        return {
            "name": name,
            "file": target.name,
            "size_bytes": target.stat().st_size,
            "sha256": _sha256(target),
            "license": "Apache-2.0 (SpeechBrain ECAPA-TDNN)",
            "max_abs_diff": None,
            **meta,
        }

    if name in ("yunet", "sface"):
        from forensix.hub import fetch
        from forensix.identity.face import SFACE, YUNET

        src = fetch(YUNET if name == "yunet" else SFACE)
        shutil.copyfile(src, target)
        return {
            "name": name,
            "file": target.name,
            "size_bytes": target.stat().st_size,
            "sha256": _sha256(target),
            "license": "MIT (YuNet)" if name == "yunet" else "Apache-2.0 (SFace, OpenCV Zoo)",
            "max_abs_diff": 0.0,
            **meta,
        }

    det = forensix.load(name, device="cpu")
    spec = get_spec(name)
    net = det.network.eval().cpu()

    if name in ("aasist-l", "aasist"):
        wrapper: nn.Module = _AASISTExportWrapper(net).eval()
        rng = torch.Generator().manual_seed(0)
        dummy = torch.randn(1, 64600, generator=rng, dtype=torch.float32) * 0.1
        dynamic_axes = None
    elif name == "safe":
        wrapper = _SAFEExportWrapper(net).eval()
        rng = torch.Generator().manual_seed(0)
        dummy = torch.rand(1, 3, 256, 256, generator=rng, dtype=torch.float32)
        dynamic_axes = None
    elif name in ("commfor-224", "commfor"):
        wrapper = _CommForExportWrapper(net).eval()
        size = meta["input_shape"][2]
        rng = torch.Generator().manual_seed(0)
        dummy = torch.randn(1, 3, size, size, generator=rng, dtype=torch.float32)
        dynamic_axes = {"image": {0: "batch"}, "fake_prob": {0: "batch"}}
    else:
        raise ValueError(f"Unhandled model {name!r}")

    tmp = target.with_suffix(".onnx.tmp")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(tmp),
            input_names=[meta["input_name"]],
            output_names=[meta["output_name"]],
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    tmp.replace(target)

    max_diff = None
    if verify:
        max_diff = round(_verify_onnx(target, wrapper, dummy, meta["input_name"], meta["output_name"]), 7)
        # Also verify SAFE wrapper matches original SAFENet directly (not just wrapper vs ONNX)
        if name == "safe":
            with torch.no_grad():
                orig_prob = det._fake_probs(dummy).cpu().numpy()
                wrap_prob = wrapper(dummy).cpu().numpy()
                safe_diff = float(np.max(np.abs(orig_prob - wrap_prob)))
                if safe_diff > 1e-3:
                    raise RuntimeError(f"SAFE wrapper mismatch vs SAFEDetector: {safe_diff:.6f}")
                max_diff = round(max(max_diff, safe_diff), 7)

    return {
        "name": name,
        "file": target.name,
        "size_bytes": target.stat().st_size,
        "sha256": _sha256(target),
        "license": spec.license,
        "max_abs_diff": max_diff,
        **meta,
    }


def export_bundle(
    out_dir: str | Path,
    models: tuple[str, ...] | list[str] = DEFAULT_BUNDLE,
    opset: int = 17,
    verify: bool = True,
    include_physics_ref: bool = True,
) -> dict[str, Any]:
    """Export multiple models + packaged Stouffer Z physics reference + models.json manifest."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    entries = {}
    for m in models:
        print(f"[forensix.export] exporting {m} -> {out_path / f'{m}.onnx'} ...", flush=True)
        entry = export_model(m, out_path, opset=opset, verify=verify)
        size_mb = entry["size_bytes"] / (1024 * 1024)
        print(f"  done ({size_mb:.2f} MB, max_abs_diff={entry['max_abs_diff']})", flush=True)
        entries[m] = entry

    physics_ref_file = None
    if include_physics_ref:
        src_ref = Path(__file__).resolve().parent / "physics" / "reference.json"
        if src_ref.exists():
            dst_ref = out_path / "physics_reference.json"
            shutil.copyfile(src_ref, dst_ref)
            physics_ref_file = dst_ref.name

    manifest = {
        "format": "forensix-browser-bundle/1",
        "models": entries,
        "physics_reference": physics_ref_file,
    }
    (out_path / "models.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def fetch_ort_runtime(dest_dir: str | Path) -> list[Path]:
    """Download pinned onnxruntime-web JS + WASM runtime locally for 100% offline MV3 extensions."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    saved = []
    for fname in ORT_FILES:
        target = dest / fname
        if not target.exists():
            url = ORT_CDN_BASE + fname
            print(f"[forensix.export] fetching {url} -> {target}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "ForensiX-Export/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                target.write_bytes(resp.read())
        saved.append(target)
    return saved


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Export ForensiX models to ONNX for local browser & edge inference.")
    ap.add_argument("--models", nargs="+", choices=list(EXPORTABLE), help="Models to export")
    ap.add_argument("--out", type=Path, help="Output directory for .onnx files and models.json")
    ap.add_argument("--bundle", type=Path, help="Export the default browser bundle (aasist-l, safe, commfor-224) + physics reference to this folder")
    ap.add_argument("--with-identity", action="store_true", help="Include yunet, sface, and ecapa ONNX models for local *.forensix.json per-person shields")
    ap.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    ap.add_argument("--no-verify", action="store_true", help="Skip ONNX Runtime numerical parity check")
    ap.add_argument("--fetch-ort", type=Path, help="Also vendor onnxruntime-web JS/WASM locally into this directory")
    args = ap.parse_args(argv)

    out_dir = args.bundle or args.out
    models = list(args.models or DEFAULT_BUNDLE)
    if args.with_identity:
        for m in IDENTITY_BUNDLE:
            if m not in models:
                models.append(m)
    if out_dir:
        export_bundle(out_dir, models=models, opset=args.opset, verify=not args.no_verify)
    if args.fetch_ort:
        fetch_ort_runtime(args.fetch_ort)
    if not out_dir and not args.fetch_ort:
        ap.error("Specify --bundle <dir>, --out <dir>, or --fetch-ort <dir>")


if __name__ == "__main__":
    main()
