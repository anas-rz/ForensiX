import numpy as np
import pytest

import forensix
from forensix.audio.detector import split_windows
from forensix.audio.io import load_audio
from forensix.metrics import compute_eer
from forensix.types import Prediction


def test_registry():
    assert {"aasist", "aasist-l"} <= set(forensix.list_models("audio"))
    assert forensix.list_models("graph") == []
    assert forensix.info("aasist").license == "MIT"
    with pytest.raises(KeyError, match="Unknown model"):
        forensix.info("nope")


def test_prediction_label():
    assert Prediction("m", 0.7).label == "fake"
    assert Prediction("m", 0.2).label == "real"
    assert Prediction("m", 0.2, threshold=0.1).is_fake


def test_split_windows_short_clip_is_repeat_padded():
    w = split_windows(np.arange(3, dtype=np.float32), 7)
    assert w.tolist() == [[0, 1, 2, 0, 1, 2, 0]]


def test_split_windows_long_clip_covers_tail():
    w = split_windows(np.arange(10, dtype=np.float32), 4)
    assert w.shape == (3, 4)
    assert w[-1].tolist() == [6, 7, 8, 9]
    assert split_windows(np.arange(8, dtype=np.float32), 4).shape == (2, 4)


def test_load_audio_resamples_and_downmixes(tmp_path):
    import soundfile as sf

    stereo = np.random.default_rng(0).uniform(-0.5, 0.5, (8000, 2)).astype(np.float32)
    sf.write(tmp_path / "a.wav", stereo, 8000)
    x = load_audio(tmp_path / "a.wav", target_sr=16000)
    assert x.dtype == np.float32 and x.shape == (16000,)
    with pytest.raises(ValueError, match="sample_rate"):
        load_audio(stereo, target_sr=16000)


def test_eer():
    assert compute_eer([0.9, 0.8], [0.1, 0.2])[0] == 0.0
    assert compute_eer([0.1, 0.2], [0.9, 0.8])[0] == 1.0
    eer, _ = compute_eer([0.9, 0.3], [0.1, 0.5])
    assert eer == pytest.approx(0.5)


def test_convert_fairseq_state_dict():
    from forensix.audio.xlsr import convert_fairseq_state_dict

    p = "ssl_model.model."
    fairseq = {
        "module.pos_S": 0,
        p + "feature_extractor.conv_layers.3.0.weight": 1,
        p + "feature_extractor.conv_layers.3.2.1.bias": 2,
        p + "layer_norm.weight": 3,
        p + "post_extract_proj.bias": 4,
        p + "encoder.pos_conv.0.weight_g": 5,
        p + "encoder.layers.7.self_attn.q_proj.weight": 6,
        p + "encoder.layers.7.self_attn_layer_norm.bias": 7,
        p + "encoder.layers.7.fc2.weight": 8,
        p + "encoder.layers.7.final_layer_norm.weight": 9,
        p + "encoder.layer_norm.bias": 10,
        p + "quantizer.vars": 11,
        p + "mask_emb": 12,
    }
    assert convert_fairseq_state_dict(fairseq) == {
        "pos_S": 0,
        p + "feature_extractor.conv_layers.3.conv.weight": 1,
        p + "feature_extractor.conv_layers.3.layer_norm.bias": 2,
        p + "feature_projection.layer_norm.weight": 3,
        p + "feature_projection.projection.bias": 4,
        p + "encoder.pos_conv_embed.conv.parametrizations.weight.original0": 5,
        p + "encoder.layers.7.attention.q_proj.weight": 6,
        p + "encoder.layers.7.layer_norm.bias": 7,
        p + "encoder.layers.7.feed_forward.output_dense.weight": 8,
        p + "encoder.layers.7.final_layer_norm.weight": 9,
        p + "encoder.layer_norm.bias": 10,
    }


def test_split_windows_without_padding_keeps_short_clips_whole():
    x = np.arange(3, dtype=np.float32)
    assert split_windows(x, 7, pad_short=False).tolist() == [[0, 1, 2]]
    assert split_windows(np.arange(10, dtype=np.float32), 4, pad_short=False).shape == (3, 4)


def test_roc_auc_and_average_precision():
    from forensix.metrics import average_precision, roc_auc

    assert roc_auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert roc_auc([0.5], [0.5]) == 0.5
    assert roc_auc([0.9, 0.3], [0.5, 0.1]) == 0.75
    assert average_precision([0.9, 0.8], [0.1]) == 1.0
    # ranking: fake 0.9, real 0.5, fake 0.3 -> AP = 0.5*1 + 0.5*(2/3)
    assert average_precision([0.9, 0.3], [0.5]) == pytest.approx(0.5 + 1 / 3)


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="needs ffmpeg")
def test_load_audio_ffmpeg_fallback(tmp_path):
    import subprocess

    import soundfile as sf

    t = np.arange(8000) / 8000
    sf.write(tmp_path / "a.wav", (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), 8000)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(tmp_path / "a.wav"), str(tmp_path / "a.m4a")], check=True)
    x = load_audio(tmp_path / "a.m4a", target_sr=16000)
    assert x.dtype == np.float32 and abs(len(x) - 16000) < 2000
    assert 0.2 < np.abs(x).max() < 0.4


def test_binary_summary():
    from forensix.metrics import binary_summary

    s = binary_summary([0.9, 0.6, 0.4], [0.1, 0.2], threshold=0.5)
    assert s["auc"] == 1.0 and s["real_acc"] == 1.0 and s["fake_acc"] == pytest.approx(0.6667, abs=1e-4)
    assert s["n_fake"] == 3 and s["n_real"] == 2


def test_anomaly_prediction_and_summary_without_threshold():
    from forensix.metrics import binary_summary

    p = Prediction("m", 3.7, threshold=None, score_type="anomaly")
    assert p.is_fake is None and p.label is None
    s = binary_summary([5.0, 4.0], [1.0, 2.0], threshold=None)
    assert s["auc"] == 1.0 and "balanced_acc" not in s


def test_iso_30107_3_pad_metrics_single_and_multi_attack():
    from forensix.metrics import binary_summary, bpcer_at_apcer, pad_metrics

    # Single attack class: 1/4 fakes missed (APCER=0.25), 1/4 reals flagged (BPCER=0.25) -> ACER=HTER=0.25
    fake = [0.9, 0.8, 0.7, 0.3]
    real = [0.1, 0.2, 0.4, 0.6]
    m = pad_metrics(fake, real, threshold=0.5)
    assert m["standard"] == "ISO/IEC 30107-3"
    assert m["apcer"] == 0.25 and m["bpcer"] == 0.25 and m["acer"] == 0.25 and m["hter"] == 0.25

    # Multi-attack species (ISO/IEC 30107-3 worst-case APCER = max over PAIS)
    # print: 0/2 missed (0.0); replay: 2/2 missed (1.0) -> APCER=1.0, overall miss=0.5, BPCER=0.25
    # ACER = (1.0 + 0.25) / 2 = 0.625, HTER = (0.5 + 0.25) / 2 = 0.375
    m2 = pad_metrics([0.9, 0.8, 0.3, 0.2], real, threshold=0.5, attack_labels=["print", "print", "replay", "replay"])
    assert m2["apcer"] == 1.0 and m2["worst_attack"] == "replay"
    assert m2["apcer_by_attack"] == {"print": 0.0, "replay": 1.0}
    assert m2["acer"] == 0.625 and m2["hter"] == 0.375

    # Operating-point BPCER @ APCER <= 5%: for cleanly separated distributions, BPCER=0.0
    bp, thr = bpcer_at_apcer([0.8, 0.85, 0.9, 0.95], [0.1, 0.2, 0.3, 0.4], target_apcer=0.05)
    assert bp == 0.0 and thr == pytest.approx(0.8)

    # binary_summary also exposes ISO PAD fields when threshold is provided
    bs = binary_summary(fake, real, threshold=0.5, attack_labels=["a", "a", "b", "b"])
    assert bs["apcer"] == 0.5 and bs["bpcer"] == 0.25 and bs["acer"] == 0.375 and bs["worst_attack"] == "b"
