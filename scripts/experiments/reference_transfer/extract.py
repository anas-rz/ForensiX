"""Features for the reference-transfer experiment (see README.md).

voice: wav2vec 2.0 base (Apache-2.0) on the ASVspoof 2019 LA sample of scripts/benchmark_person_anomaly.py:
       per clip, the time-mean of every hidden layer (13 x 768), and frame features (every 2nd frame)
       of layers 3, 6 and 9.
faces: DINOv2-S/14 (Apache-2.0) on every SDFVD frame's face crop (the YuNet box enlarged 1.3x, 224 px):
       the CLS token and the 16x16 patch tokens (patch tokens on every 2nd frame), plus the SFace
       embedding from forensix.identity.anomaly.FaceEncoder for the same frame.

    python extract.py voice PARQUET PROTOCOL OUT.npy
    python extract.py faces SDFVD_DIR OUT.npy
"""

import io
import json
import random
import sys

import numpy as np
import torch

torch.set_num_threads(4)
W2V_REV = "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8"   # facebook/wav2vec2-base
FRAME_LAYERS = (3, 6, 9)


def voice(parquet, protocol, out):
    import pyarrow.parquet as pq
    import soundfile as sf
    from transformers import Wav2Vec2Model

    m = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base", revision=W2V_REV).eval()
    attack = {l.split()[1]: l.split()[3] for l in open(protocol)}
    t = pq.read_table(parquet).to_pandas()
    t["spk"] = [json.loads(n)["speaker_id"] for n in t.notes]
    rng, keep = random.Random(0), []
    for _, g in t.groupby("spk"):           # identical sampling to scripts/benchmark_person_anomaly.py
        r = g[g.label == 0]
        if len(r) < 8:
            continue
        f = g[g.label == 1]; keep += list(r.index) + rng.sample(list(f.index), min(40, len(f)))
    res = {}
    for n, i in enumerate(keep):
        row = t.loc[i]; w, sr = sf.read(io.BytesIO(row.audio["bytes"]), dtype="float32"); assert sr == 16000
        x = torch.from_numpy((w - w.mean()) / (w.std() + 1e-7))[None]   # the feature extractor's do_normalize
        with torch.no_grad():
            hs = m(x, output_hidden_states=True).hidden_states          # 13 x (1, T, 768)
        uid = row.path.replace(".flac", "")
        res[uid] = {"spk": row.spk, "label": int(row.label), "attack": attack.get(uid, "-"),
                    "mean": np.stack([h[0].mean(0).numpy() for h in hs]).astype(np.float16),
                    "frames": {L: hs[L][0, ::2].numpy().astype(np.float16) for L in FRAME_LAYERS}}
        if n % 200 == 0:
            print("voice", n, len(keep), flush=True)
    np.save(out, res, allow_pickle=True)


def faces(root, out):
    import glob

    import cv2
    import timm
    from safetensors.torch import load_file

    from forensix.audiovisual.avid import DINO_WEIGHTS
    from forensix.hub import fetch
    from forensix.identity.anomaly import FaceEncoder

    enc = FaceEncoder()
    dino = timm.create_model("vit_small_patch14_dinov2", pretrained=False, img_size=224)
    sd = load_file(str(fetch(DINO_WEIGHTS)))
    pe = sd["pos_embed"]   # resample the 37x37 position grid of the 518 px checkpoint to 16x16
    cls, grid = pe[:, :1], pe[:, 1:].reshape(1, 37, 37, -1).permute(0, 3, 1, 2)
    grid = torch.nn.functional.interpolate(grid, size=(16, 16), mode="bicubic", align_corners=False)
    sd["pos_embed"] = torch.cat([cls, grid.permute(0, 2, 3, 1).reshape(1, 256, -1)], 1)
    dino.load_state_dict(sd); dino.eval()
    mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
    res = {}
    for kind, pre in (("real", "v"), ("fake", "vs")):
        for f in sorted(glob.glob(f"{root}/videos_{kind}/*.mp4")):
            pid = int(f.split("/")[-1][len(pre):-4]); cap = cv2.VideoCapture(f); rows = []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                rgb = fr[:, :, ::-1].copy(); face = enc.detect(rgb)
                if face is None:
                    continue
                e = enc.embed_frame(rgb)
                x, y, w, h = face[:4]; cx, cy, s = x + w / 2, y + h / 2, 1.3 * max(w, h)
                M = np.float32([[224 / s, 0, 112 - cx * 224 / s], [0, 224 / s, 112 - cy * 224 / s]])
                crop = cv2.warpAffine(rgb, M, (224, 224), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                t = torch.from_numpy(((crop.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1))[None]
                with torch.no_grad():
                    tok = dino.forward_features(t)[0]             # (1 + 256, 384)
                rows.append((e, tok[0].numpy(), tok[1:].numpy()))
            k = len(rows)
            res[(kind, pid)] = None if not k else {
                "sface": np.stack([r[0] for r in rows]), "cls": np.stack([r[1] for r in rows]).astype(np.float16),
                "patch_idx": np.arange(0, k, 2), "patches": np.stack([rows[i][2] for i in range(0, k, 2)]).astype(np.float16)}
            print(kind, pid, k, flush=True)
    np.save(out, res, allow_pickle=True)


if __name__ == "__main__":
    {"voice": voice, "faces": faces}[sys.argv[1]](*sys.argv[2:])
