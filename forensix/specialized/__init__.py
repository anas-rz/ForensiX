"""Person-specialized deepfake detection module for ForensiX.

For **real-media-only** per-person protection (recommended — see
``person_anomaly_benchmark.md``), use :class:`PersonAnomaly` (``person-anomaly``),
which uses frozen pretrained SFace / ECAPA-TDNN identity embeddings and achieves
0.989 face AUC and 0.914 voice AUC without requiring fake training samples.

For **supervised / LoRA PEFT** adaptation when you also have labelled negatives or
fakes, this module provides:

- ``TinyPersonModel``: Teeny tiny architecture (~23k parameters) with LoRA PEFT.
- ``train_person_model``: Train or PEFT fine-tune a model for one person on CPU.
- ``pretrain_base_model``: Pre-train base models on public real vs fake subsets.
- ``PersonDetector``: Standard ForensiX detector interface with ``predict()``.
"""

from pathlib import Path

from forensix.identity.anomaly import PersonAnomaly
from forensix.registry import ModelSpec, register
from forensix.specialized.detector import PersonDetector
from forensix.specialized.features import (
    DIM_AUDIO,
    DIM_AUDIOVISUAL,
    DIM_IMAGE,
    DIM_VIDEO,
    extract_audio_features,
    extract_audiovisual_features,
    extract_features,
    extract_image_features,
    extract_video_features,
    generate_synthetic_perturbations,
)
from forensix.specialized.model import LoRALinear, TinyPersonModel
from forensix.specialized.train import (
    load_person_model,
    pretrain_base_model,
    save_person_model,
    train_person_model,
)

__all__ = [
    "DIM_AUDIO",
    "DIM_AUDIOVISUAL",
    "DIM_IMAGE",
    "DIM_VIDEO",
    "LoRALinear",
    "PersonAnomaly",
    "PersonDetector",
    "TinyPersonModel",
    "extract_audio_features",
    "extract_audiovisual_features",
    "extract_features",
    "extract_image_features",
    "extract_video_features",
    "generate_synthetic_perturbations",
    "load_person_model",
    "pretrain_base_model",
    "save_person_model",
    "train_person_model",
]


def _build(weights_path: Path | str | None, device: str = "cpu") -> PersonDetector:
    if weights_path is None:
        raise ValueError(
            "person-detector requires a trained checkpoint. For real-media-only enrollment, "
            "prefer person-anomaly (forensix.identity.PersonAnomaly); or train a supervised "
            "person-detector with forensix.specialized.train_person_model(...) and pass weights_path=..."
        )
    return load_person_model(weights_path, device=device)


register(
    ModelSpec(
        name="person-detector",
        family="specialized",
        builder=_build,
        weights=None,
        license="MIT (ForensiX). Face features: SFace / YuNet (Apache-2.0 / MIT).",
        source="",
        paper="",
        description="Lightweight supervised/PEFT (LoRA) per-person detector (~23k params). "
        "Prefer person-anomaly for real-media-only enrollment (see person_anomaly_benchmark.md); "
        "use person-detector when fine-tuning with labelled negatives or fakes.",
    )
)
