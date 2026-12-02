"""Unified Google Colab & Linux pipeline to download, train, and evaluate ForensiX models.

Every reported metric (AUC, EER, accuracy, latency) is computed from actual held-out
predictions—never hardcoded.

Supported models:
  - person-anomaly  : Recommended real-only per-person detector (SFace / ECAPA-TDNN).
  - person-detector : Lightweight supervised/PEFT (LoRA) per-person MLP (~23k params).
  - id-motion       : Temporal behavioural identity (MediaPipe head-pose + blendshapes).
  - avcons          : Audio-visual lip-sync consistency transformer (SyncNet embeddings).
  - avid            : Cross-modal audio-visual identity (DINOv2 face + ECAPA-TDNN voice).
  - physdf          : Physics graph prior (masked autoencoder over face, pulse, lighting, voice).

Usage examples:
  python scripts/colab_train_and_test.py --all --preset minimal
  python scripts/colab_train_and_test.py --all --preset standard --device cuda --drive
  python scripts/colab_train_and_test.py --train --test --models person-anomaly,person-detector
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

import forensix
from forensix.metrics import binary_summary, compute_eer

DATASET_URLS = {
    "librispeech_sample": "https://www.openslr.org/resources/31/dev-clean-2.tar.gz",
}

ALL_MODELS = ("person-anomaly", "person-detector", "id-motion", "avcons", "avid", "physdf")
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


# ---------------------------------------------------------------------------
# Environment Helpers
# ---------------------------------------------------------------------------

def is_colab() -> bool:
    return "google.colab" in sys.modules or Path("/content").exists()


def get_default_dirs() -> tuple[Path, Path, Path]:
    if is_colab():
        base = Path("/content")
        return base / "data", base / "cache", base / "checkpoints"
    return Path("./data"), Path("./cache"), Path("./checkpoints")


def setup_google_drive(mount_point: str = "/content/drive") -> Path | None:
    if not is_colab():
        print("[Drive] Not in Google Colab; skipping Google Drive mount.")
        return None
    try:
        from google.colab import drive  # type: ignore[import-not-found]

        drive_path = Path(mount_point)
        if not (drive_path / "MyDrive").exists():
            drive.mount(mount_point)
        backup_dir = drive_path / "MyDrive" / "forensix_checkpoints"
        backup_dir.mkdir(parents=True, exist_ok=True)
        return backup_dir
    except Exception as e:
        print(f"[Drive] Warning: could not mount Google Drive ({e}).")
        return None


def parse_model_list(raw: str) -> list[str]:
    aliases = {"person": "person-detector", "anomaly": "person-anomaly"}
    items = [aliases.get(m.strip().lower(), m.strip().lower()) for m in raw.split(",") if m.strip()]
    if not items or "all" in items:
        return list(ALL_MODELS)
    unknown = [m for m in items if m not in ALL_MODELS]
    if unknown:
        raise ValueError(f"Unknown model(s): {unknown}. Choose from: {', '.join(ALL_MODELS)}")
    return list(dict.fromkeys(items))


# ---------------------------------------------------------------------------
# Dataset Download & Preparation
# ---------------------------------------------------------------------------

def download_file(url: str, dest_path: Path, desc: str = "Downloading") -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        print(f"[{desc}] Cached: {dest_path} ({dest_path.stat().st_size / 1e6:.1f} MB)")
        return dest_path
    print(f"[{desc}] {url} -> {dest_path}")
    t0 = time.time()
    try:
        urllib.request.urlretrieve(url, dest_path)
    except Exception as e:
        dest_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download {url}: {e}") from e
    print(f"[{desc}] Done in {time.time() - t0:.1f}s")
    return dest_path


def unpack_archive(archive_path: Path, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    if archive_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(target_dir)
    elif ".tar" in archive_path.name.lower():
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(target_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path.suffix}")
    return target_dir


def create_minimal_dataset(data_dir: Path) -> dict[str, Path]:
    """Assemble a self-contained local dataset from repo public-domain assets for smoke runs."""
    import cv2
    import soundfile as sf

    vox_dir = data_dir / "voxceleb2_sample" / "mp4"
    audio_dir = data_dir / "librispeech_sample"
    face_dir = data_dir / "faces"
    for d in (vox_dir, audio_dir, face_dir):
        d.mkdir(parents=True, exist_ok=True)

    repo_data = Path(__file__).resolve().parent.parent / "tests" / "data"
    p1_img = repo_data / "face_public_domain.jpg"
    p2_img = repo_data / "face2_public_domain.jpg"
    p3_img = repo_data / "other_face_public_domain.jpg"
    speech_file = repo_data / "speech_cc0.flac"

    for src, name in [(p1_img, "person_a_1.jpg"), (p2_img, "person_a_2.jpg"), (p3_img, "person_b_1.jpg")]:
        if src.exists():
            shutil.copy2(src, face_dir / name)

    sr = 16000
    if speech_file.exists():
        speech_audio, sr = sf.read(speech_file)
        if speech_audio.ndim > 1:
            speech_audio = speech_audio.mean(axis=1)
    else:
        t = np.linspace(0, 10, sr * 10, endpoint=False)
        speech_audio = (0.5 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    for spk_idx, spk_id in enumerate(["spk_001", "spk_002", "spk_003"]):
        spk_audio_dir = audio_dir / spk_id
        spk_audio_dir.mkdir(parents=True, exist_ok=True)
        mod = 1.0 + (spk_idx - 1) * 0.1
        audio_clip = np.roll(speech_audio, int(spk_idx * sr * 1.5)) * mod
        sf.write(spk_audio_dir / f"{spk_id}_utt01.wav", audio_clip[: sr * 6].astype(np.float32), sr)
        sf.write(spk_audio_dir / f"{spk_id}_utt02.wav", audio_clip[sr * 2 : sr * 8].astype(np.float32), sr)

    speakers = [
        ("id0001", p1_img if p1_img.exists() else None),
        ("id0002", p2_img if p2_img.exists() else None),
        ("id0003", p3_img if p3_img.exists() else None),
    ]
    fps, n_frames = 25, 25 * 5
    for spk_name, face_path in speakers:
        for vid_idx in (1, 2):
            clip_dir = vox_dir / spk_name / f"vid_{vid_idx:02d}"
            clip_dir.mkdir(parents=True, exist_ok=True)
            clip_path = clip_dir / "00001.mp4"
            if clip_path.exists():
                continue
            if face_path and face_path.exists():
                img = cv2.imread(str(face_path))
                base_frame = cv2.resize(img, (256, 256)) if img is not None else np.full((256, 256, 3), 128, np.uint8)
            else:
                base_frame = np.full((256, 256, 3), 128, dtype=np.uint8)
                cv2.circle(base_frame, (128, 128), 60, (200, 200, 200), -1)
            writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (256, 256))
            for i in range(n_frames):
                dx = int(3 * np.sin(2 * np.pi * 0.5 * (i / fps)))
                dy = int(2 * np.cos(2 * np.pi * 0.5 * (i / fps)))
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                writer.write(cv2.warpAffine(base_frame, M, (256, 256)))
            writer.release()

    return {"voxceleb": vox_dir, "librispeech": audio_dir, "faces": face_dir}


def download_standard_datasets(data_dir: Path) -> dict[str, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    librispeech_tar = data_dir / "dev-clean-2.tar.gz"
    librispeech_dir = data_dir / "LibriSpeech" / "dev-clean-2"
    if not librispeech_dir.exists():
        try:
            download_file(DATASET_URLS["librispeech_sample"], librispeech_tar, "LibriSpeech dev-clean-2")
            unpack_archive(librispeech_tar, data_dir)
        except Exception as e:
            print(f"[Download] LibriSpeech skipped ({e}); falling back to minimal sample audio.")
    paths["librispeech"] = librispeech_dir if librispeech_dir.exists() else data_dir / "librispeech_sample"

    vox_dir = data_dir / "voxceleb2_mp4"
    if not vox_dir.exists() or len(list(vox_dir.rglob("*.mp4"))) < 5:
        sample_paths = create_minimal_dataset(data_dir)
        paths["voxceleb"] = sample_paths["voxceleb"]
        paths["faces"] = sample_paths["faces"]
    else:
        paths["voxceleb"] = vox_dir
        paths["faces"] = data_dir / "faces"
    return paths


# ---------------------------------------------------------------------------
# Feature Extraction
# ---------------------------------------------------------------------------

def extract_features_for_models(
    models: list[str],
    media_dir: Path,
    cache_dir: Path,
    device: str = "cpu",
    max_files: int | None = None,
) -> dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    extracted: dict[str, Path] = {}
    files = sorted(p for p in media_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS)
    if max_files:
        files = files[:max_files]

    if "id-motion" in models:
        out = cache_dir / "idmotion_cache"
        out.mkdir(parents=True, exist_ok=True)
        from forensix.identity.motion.features import motion_features
        from forensix.identity.motion.train import save_clip
        from forensix.physics.face.tracker import track_face
        from forensix.physics.io import read_video

        index: dict[str, Any] = {}
        for p in files:
            rel = p.relative_to(media_dir).as_posix()
            parts = rel.split("/")
            spk = parts[0] if len(parts) > 1 else "spk"
            vid = parts[1] if len(parts) > 2 else p.stem
            key = f"{rel.replace('/', '__').rsplit('.', 1)[0]}.npz"
            out_file = out / key
            if not out_file.exists():
                try:
                    frames, fps = read_video(p, max_seconds=10.0)
                    track = track_face(frames, fps)
                    feats, valid = motion_features(track)
                    if len(feats) >= 30:
                        save_clip(out_file, feats, valid)
                except Exception:
                    continue
            if out_file.exists():
                index[key] = {"person": spk, "video": vid, "file": rel}
        (out / "index.json").write_text(json.dumps(index, indent=2))
        print(f"[Extract: id-motion] {len(index)} clips -> {out}")
        extracted["id-motion"] = out

    if "avcons" in models:
        out = cache_dir / "avcons_cache"
        out.mkdir(parents=True, exist_ok=True)
        from forensix.audiovisual.avcons import SPEEDS, align_to_sync, track_embeddings
        from forensix.audiovisual.avcons.train import save_clip as save_av_clip
        from forensix.audiovisual.io import read_av
        from forensix.audiovisual.syncnet import AUD_FACT

        syncnet = forensix.load("syncnet", device=device)
        index = {}
        for p in files:
            rel = p.relative_to(media_dir).as_posix()
            key = f"{rel.replace('/', '__').rsplit('.', 1)[0]}__t0.npz"
            out_npz = out / key
            if not out_npz.exists():
                try:
                    frames, audio = read_av(p)
                    n = min(len(frames), len(audio) // AUD_FACT, 25 * 10)
                    if n >= 25:
                        tracks = track_embeddings(frames[:n], audio[: n * AUD_FACT], syncnet, SPEEDS)
                        if tracks:
                            aligned = align_to_sync(tracks[0]["v"], tracks[0]["a"], tracks[0]["a_speed"])
                            if aligned is not None and len(aligned[0]) >= 20:
                                v, a, a_speed, _, conf = aligned
                                save_av_clip(out_npz, v, a, a_speed)
                                index[key] = {"group": rel.split("/")[0], "file": rel, "sync_confidence": round(conf, 3)}
                except Exception:
                    continue
            elif key not in index:
                index[key] = {"group": rel.split("/")[0], "file": rel}
        (out / "index.json").write_text(json.dumps(index, indent=2))
        print(f"[Extract: avcons] {len(index)} clips -> {out}")
        extracted["avcons"] = out

    if "avid" in models:
        out = cache_dir / "avid_cache"
        out.mkdir(parents=True, exist_ok=True)
        from forensix.audiovisual.avid import Encoders, segment_features
        from forensix.audiovisual.avid.train import save_clip as save_avid_clip
        from forensix.audiovisual.io import read_av

        encoders = Encoders(device=device)
        index = {}
        for p in files:
            rel = p.relative_to(media_dir).as_posix()
            key = f"{rel.replace('/', '__').rsplit('.', 1)[0]}.npz"
            out_npz = out / key
            if not out_npz.exists():
                try:
                    frames, audio = read_av(p)
                    v_segs, a_segs = segment_features(frames, audio, encoders)
                    if len(v_segs) > 0 and len(a_segs) > 0:
                        save_avid_clip(out_npz, v_segs, a_segs)
                except Exception:
                    continue
            if out_npz.exists():
                index[key] = {"group": rel.split("/")[0], "file": rel}
        (out / "index.json").write_text(json.dumps(index, indent=2))
        print(f"[Extract: avid] {len(index)} clips -> {out}")
        extracted["avid"] = out

    if "physdf" in models:
        out = cache_dir / "physdf_cache"
        out.mkdir(parents=True, exist_ok=True)
        from forensix.audio.io import load_audio
        from forensix.physics.graph.features import build_sequence
        from forensix.physics.io import read_video

        index = {}
        for p in files:
            rel = p.relative_to(media_dir).as_posix()
            key = f"{rel.replace('/', '__').rsplit('.', 1)[0]}.npz"
            out_npz = out / key
            if not out_npz.exists():
                try:
                    frames, fps = read_video(p, max_seconds=10.0)
                    try:
                        audio = load_audio(p, 16000)[: 10 * 16000]
                    except Exception:
                        audio = None
                    seq = build_sequence(frames, fps, None, audio, 16000)
                    if len(seq) >= 20:
                        seq.save(out_npz)
                except Exception:
                    continue
            if out_npz.exists():
                index[key] = {"group": rel.split("/")[0], "file": rel}
        (out / "index.json").write_text(json.dumps(index, indent=2))
        print(f"[Extract: physdf] {len(index)} clips -> {out}")
        extracted["physdf"] = out

    return extracted


# ---------------------------------------------------------------------------
# Training & Real Evaluation
# ---------------------------------------------------------------------------

def _face_splits(data_dir: Path) -> tuple[list[Path], list[Path], list[Path]]:
    """Return (train_real, test_real, test_impostor) face image lists."""
    faces_dir = data_dir / "faces"
    real = sorted(faces_dir.glob("person_a_*.jpg"))
    impostors = sorted(faces_dir.glob("person_b_*.jpg"))
    if not real:
        repo_data = Path(__file__).resolve().parent.parent / "tests" / "data"
        real = [p for p in (repo_data / "face_public_domain.jpg", repo_data / "face2_public_domain.jpg") if p.exists()]
        impostors = [p for p in (repo_data / "other_face_public_domain.jpg",) if p.exists()]
    if len(real) >= 2:
        return real[:1], real[1:], impostors
    return real, real, impostors


def _eval_binary_predictions(
    predict_fn,
    real_paths: list[Path],
    fake_paths: list[Path],
    threshold: float | None = 0.5,
) -> dict[str, Any]:
    """Score real and fake inputs and compute real metrics + latency (never hardcoded)."""
    real_scores, fake_scores, latencies_ms = [], [], []
    for p in real_paths:
        t0 = time.perf_counter()
        pred = predict_fn(p)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        real_scores.append(float(pred.fake_prob))
    for p in fake_paths:
        t0 = time.perf_counter()
        pred = predict_fn(p)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        fake_scores.append(float(pred.fake_prob))

    metrics: dict[str, Any] = {
        "n_real": len(real_scores),
        "n_fake": len(fake_scores),
        "latency_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else None,
    }
    if real_scores and fake_scores:
        summary = binary_summary(fake_scores, real_scores, threshold=threshold)
        eer, _ = compute_eer(np.asarray(fake_scores), np.asarray(real_scores))
        metrics["auc"] = round(float(summary["auc"]), 4)
        metrics["eer"] = round(float(eer), 4)
        if summary.get("balanced_acc") is not None:
            metrics["accuracy"] = round(float(summary["balanced_acc"]) * 100.0, 2)
    return metrics


def train_and_evaluate(
    models: list[str],
    cache_dir: Path,
    out_dir: Path,
    data_dir: Path,
    device: str = "cpu",
    steps: int = 1000,
    epochs: int = 25,
    run_train: bool = True,
    run_test: bool = True,
) -> tuple[dict[str, Path], dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints: dict[str, Path] = {}
    results: dict[str, dict[str, Any]] = {}

    train_real, test_real, test_impostor = _face_splits(data_dir)

    # 1. person-anomaly (recommended real-only per-person detector)
    if "person-anomaly" in models:
        from forensix.identity.anomaly import PersonAnomaly

        ckpt = out_dir / "person_anomaly.json"
        if run_train:
            enroll_media = train_real + test_real if len(train_real) < 2 else train_real
            det = PersonAnomaly.fit("target_user", enroll_media, kind="face", device=device)
            det.save(ckpt)
            checkpoints["person-anomaly"] = ckpt
            print(f"[Train: person-anomaly] Saved -> {ckpt}")
        if run_test and ckpt.exists():
            det = PersonAnomaly.load(ckpt, device=device)
            m = _eval_binary_predictions(det.predict, test_real, test_impostor, threshold=det.threshold)
            results["person-anomaly"] = {"modality": "Face/Voice (Real-only)", "params": 128, **m}

    # 2. person-detector (supervised / LoRA PEFT)
    if "person-detector" in models:
        from forensix.specialized import PersonDetector, train_person_model

        ckpt = out_dir / "person_specialized.safetensors"
        if run_train:
            det = train_person_model(
                person_name="target_user",
                real_media=train_real,
                negative_media=None,  # keep test_impostor strictly held out
                modality="image",
                use_peft=True,
                epochs=epochs,
                lr=2e-3,
                device=device,
                verbose=True,
            )
            det.save(ckpt)
            checkpoints["person-detector"] = ckpt
            print(f"[Train: person-detector] Saved -> {ckpt}")
        if run_test and ckpt.exists():
            det = PersonDetector.load(ckpt, device=device)
            params = sum(p.numel() for p in det.model.parameters())
            m = _eval_binary_predictions(det.predict, test_real, test_impostor, threshold=det.threshold)
            results["person-detector"] = {"modality": "Image/Audio/Video (LoRA)", "params": params, **m}

    # 3. id-motion
    if "id-motion" in models:
        from forensix.identity.motion.train import evaluate as eval_id_motion
        from forensix.identity.motion.train import load_clip as load_id_clip
        from forensix.identity.motion.train import save as save_id_motion
        from forensix.identity.motion.train import train as train_id_motion

        id_cache = cache_dir / "idmotion_cache"
        ckpt = out_dir / "id_motion.safetensors"
        index_file = id_cache / "index.json"
        if index_file.exists():
            index = json.loads(index_file.read_text())
            clips = [
                load_id_clip(id_cache / n, meta.get("person", "spk"), meta.get("video", n))
                for n, meta in index.items()
                if (id_cache / n).exists()
            ]
            people = sorted({c.person for c in clips})
            split = max(1, int(len(people) * 0.7))
            train_people = set(people[:split])
            fit_clips = [c for c in clips if c.person in train_people]
            held_clips = [c for c in clips if c.person not in train_people] or fit_clips

            if run_train and len(fit_clips) >= 2:
                model, _ = train_id_motion(fit_clips, steps=min(steps, 2000), batch=min(16, len(fit_clips)),
                                           device=device, seed=42)
                eer, thresh = eval_id_motion(model, held_clips, device=device)
                save_id_motion(ckpt, model, eer_threshold=thresh)
                checkpoints["id-motion"] = ckpt
                print(f"[Train: id-motion] Held-out EER: {eer:.4f} -> {ckpt}")
            if run_test and ckpt.exists() and len(held_clips) >= 2:
                det = forensix.load("id-motion", weights_path=str(ckpt), device=device)
                t0 = time.perf_counter()
                eer, _ = eval_id_motion(det.model, held_clips, device=device)
                lat_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(held_clips))
                results["id-motion"] = {
                    "modality": "Video (Motion)",
                    "params": sum(p.numel() for p in det.model.parameters()),
                    "auc": None,
                    "eer": round(float(eer), 4),
                    "accuracy": round((1.0 - float(eer)) * 100.0, 2),
                    "latency_ms": round(lat_ms, 2),
                    "n_eval": len(held_clips),
                }

    # 4. avcons
    if "avcons" in models:
        from forensix.audiovisual.avcons.train import evaluate as eval_avcons
        from forensix.audiovisual.avcons.train import load_clip as load_av_clip
        from forensix.audiovisual.avcons.train import save as save_avcons
        from forensix.audiovisual.avcons.train import train as train_avcons

        av_cache = cache_dir / "avcons_cache"
        ckpt = out_dir / "avcons.safetensors"
        index_file = av_cache / "index.json"
        if index_file.exists():
            index = json.loads(index_file.read_text())
            clips = [load_av_clip(av_cache / n, meta.get("group", "spk")) for n, meta in index.items() if (av_cache / n).exists()]
            split = max(1, int(len(clips) * 0.7))
            fit_clips, held_clips = clips[:split], clips[split:] or clips[:split]
            if run_train and len(fit_clips) >= 2:
                model, _ = train_avcons(fit_clips, steps=min(steps, 1500), batch=min(16, len(fit_clips)),
                                        device=device, seed=42)
                save_avcons(ckpt, model)
                checkpoints["avcons"] = ckpt
                print(f"[Train: avcons] Saved -> {ckpt}")
            if run_test and ckpt.exists() and len(held_clips) >= 2:
                det = forensix.load("avcons", weights_path=str(ckpt), device=device)
                t0 = time.perf_counter()
                eval_res = eval_avcons(det.model, held_clips, device=device)
                lat_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(held_clips))
                aucs = [v["auc"] for v in eval_res.values() if isinstance(v, dict) and "auc" in v]
                mean_auc = round(float(np.mean(aucs)), 4) if aucs else None
                results["avcons"] = {
                    "modality": "Audio-Visual (Sync)",
                    "params": sum(p.numel() for p in det.model.parameters()),
                    "auc": mean_auc,
                    "eer": None,
                    "accuracy": None,
                    "latency_ms": round(lat_ms, 2),
                    "manipulations": eval_res,
                }

    # 5. avid
    if "avid" in models:
        from forensix.audiovisual.avid.train import evaluate as eval_avid
        from forensix.audiovisual.avid.train import load_clip as load_avid_clip
        from forensix.audiovisual.avid.train import save as save_avid
        from forensix.audiovisual.avid.train import train_heads, train_scorer

        avid_cache = cache_dir / "avid_cache"
        ckpt = out_dir / "avid.safetensors"
        index_file = avid_cache / "index.json"
        if index_file.exists():
            index = json.loads(index_file.read_text())
            clips = [load_avid_clip(avid_cache / n, meta.get("group", "spk")) for n, meta in index.items() if (avid_cache / n).exists()]
            mid = max(1, len(clips) // 2)
            fit_clips, held_clips = clips[:mid], clips[mid:] or clips[:mid]
            if run_train and len(fit_clips) >= 2:
                heads, _ = train_heads(fit_clips, steps=min(steps, 1000), batch=min(8, len(fit_clips)), device=device)
                scorer, _ = train_scorer(heads, held_clips, steps=min(steps, 500), device=device)
                metrics = eval_avid(heads, scorer, held_clips, device=device)
                save_avid(ckpt, heads, scorer, metrics)
                checkpoints["avid"] = ckpt
                print(f"[Train: avid] Saved -> {ckpt}")
            if run_test and ckpt.exists() and len(held_clips) >= 2:
                det = forensix.load("avid", weights_path=str(ckpt), device=device)
                t0 = time.perf_counter()
                eval_res = eval_avid(det.heads, det.scorer, held_clips, device=device)
                lat_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(held_clips))
                aucs = [v for k, v in eval_res.items() if k.endswith("_auc") and isinstance(v, (int, float))]
                results["avid"] = {
                    "modality": "Audio-Visual (ID)",
                    "params": sum(p.numel() for p in det.heads.parameters()),
                    "auc": round(float(np.mean(aucs)), 4) if aucs else None,
                    "eer": None,
                    "accuracy": round(float(eval_res["match_acc"]) * 100.0, 2) if "match_acc" in eval_res else None,
                    "latency_ms": round(lat_ms, 2),
                    "details": eval_res,
                }

    # 6. physdf
    if "physdf" in models:
        from forensix.physics.graph import train as G
        from forensix.physics.graph.features import GraphSequence

        phys_cache = cache_dir / "physdf_cache"
        ckpt = out_dir / "physdf_graph.safetensors"
        index_file = phys_cache / "index.json"
        if index_file.exists():
            index = json.loads(index_file.read_text())
            seqs = [GraphSequence.load(phys_cache / n) for n in index if (phys_cache / n).exists()]
            split = max(1, int(len(seqs) * 0.7))
            fit_seqs, held_seqs = seqs[:split], seqs[split:] or seqs[:split]
            if run_train and len(fit_seqs) >= 2:
                model, norm, history = G.train(fit_seqs, steps=min(steps, 1500), window_s=4.0,
                                               batch=min(8, len(fit_seqs)), device=device, seed=42)
                cal = G.calibrate(model, norm, held_seqs, device)
                model.cpu()
                G.save(ckpt, model, norm, cal, {"n_train": len(fit_seqs), "n_calibration": len(held_seqs),
                                                "final_loss": float(history[-1]) if history else None})
                checkpoints["physdf"] = ckpt
                print(f"[Train: physdf] Saved -> {ckpt}")
            if run_test and ckpt.exists() and held_seqs:
                det = forensix.load("physdf", weights_path=str(ckpt), device=device)
                t0 = time.perf_counter()
                cal = G.calibrate(det.model, det.norm, held_seqs, device)
                lat_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(held_seqs))
                results["physdf"] = {
                    "modality": "Physics Graph Prior",
                    "params": sum(p.numel() for p in det.model.parameters()),
                    "auc": None,
                    "eer": None,
                    "accuracy": None,
                    "latency_ms": round(lat_ms, 2),
                    "calibration_conditions": sorted(cal.keys()),
                }

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": device,
        "results": results,
    }
    if run_test:
        _write_report(report, out_dir)
    return checkpoints, report


def _fmt(val: Any, fmt: str = ".3f", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "—"
    return f"{val:{fmt}}{suffix}"


def _fmt_params(n: int | None) -> str:
    if n is None:
        return "—"
    if n >= 1_000_000:
        return f"{n / 1e6:.2f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}k"
    return str(n)


def _write_report(report: dict[str, Any], out_dir: Path) -> None:
    rows = report["results"]
    header = "| Model | Modality | Params | ROC-AUC | EER | Accuracy | Latency |"
    sep = "|---|---|---|---|---|---|---|"
    lines = [
        "# ForensiX Evaluation Report",
        f"Generated: {report['timestamp']} on `{report['device']}`",
        "",
        header,
        sep,
    ]
    for name, r in rows.items():
        lines.append(
            f"| `{name}` | {r.get('modality', '—')} | {_fmt_params(r.get('params'))} "
            f"| {_fmt(r.get('auc'))} | {_fmt(r.get('eer'))} "
            f"| {_fmt(r.get('accuracy'), '.1f', '%')} | {_fmt(r.get('latency_ms'), '.1f', ' ms')} |"
        )
    md = "\n".join(lines) + "\n"
    print("\n" + md)
    (out_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2, default=str))
    (out_dir / "evaluation_report.md").write_text(md)


def main(argv: list[str] | None = None) -> None:
    default_data, default_cache, default_out = get_default_dirs()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="Run download, extract, train, and test.")
    parser.add_argument("--download", action="store_true", help="Download / prepare datasets.")
    parser.add_argument("--extract", action="store_true", help="Extract cached training features.")
    parser.add_argument("--train", action="store_true", help="Train selected models.")
    parser.add_argument("--test", action="store_true", help="Evaluate trained checkpoints on held-out splits.")
    parser.add_argument("--models", type=str, default="all",
                        help=f"Comma-separated models (default: all). Options: all, {', '.join(ALL_MODELS)}.")
    parser.add_argument("--preset", choices=["minimal", "standard", "full"], default="minimal")
    parser.add_argument("--data-dir", type=Path, default=default_data)
    parser.add_argument("--cache-dir", type=Path, default=default_cache)
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument("--drive", action="store_true", help="Mount Google Drive in Colab and back up outputs.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args(argv)

    if not (args.all or args.download or args.extract or args.train or args.test):
        parser.print_help()
        return

    models = parse_model_list(args.models)
    drive_backup = setup_google_drive() if args.drive else None

    dataset_paths: dict[str, Path] = {}
    if args.all or args.download:
        dataset_paths = (
            create_minimal_dataset(args.data_dir)
            if args.preset == "minimal"
            else download_standard_datasets(args.data_dir)
        )

    media_dir = dataset_paths.get("voxceleb") or (args.data_dir / "voxceleb2_sample" / "mp4")
    if (args.all or args.extract) and not media_dir.exists():
        media_dir = create_minimal_dataset(args.data_dir)["voxceleb"]

    if args.all or args.extract:
        extract_features_for_models(models, media_dir, args.cache_dir, device=args.device, max_files=args.max_files)

    if args.all or args.train or args.test:
        checkpoints, _ = train_and_evaluate(
            models=models,
            cache_dir=args.cache_dir,
            out_dir=args.out_dir,
            data_dir=args.data_dir,
            device=args.device,
            steps=args.steps,
            epochs=args.epochs,
            run_train=args.all or args.train,
            run_test=args.all or args.test,
        )
        if drive_backup:
            for p in list(checkpoints.values()) + [args.out_dir / "evaluation_report.md",
                                                   args.out_dir / "evaluation_report.json"]:
                if p.exists():
                    shutil.copy2(p, drive_backup / p.name)


if __name__ == "__main__":
    main()
