"""Controls for the wav2vec 2.0 layer-3 reference score (fixed after seeing its ASVspoof result, before
running these):

(a) wrong person: held-out (B) speakers scored against a *different* speaker's real clips.
(b) pooled others: against 10 real clips from each of 5 other speakers (no reference of the person).
(c) recording session: LibriSpeech dev-clean, the benchmark's plan (scripts/benchmark_person_anomaly.py):
    each speaker's same-chapter and other-chapter real speech, at the threshold that flags 5% of
    held-out ASVspoof real clips.

    python controls.py VOICE.npy LIBRISPEECH_DEV_CLEAN OUT.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from evaluate import boot, knn_dist, report

L = 3
W2V_REV = "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8"


def w2v_means(paths):
    from transformers import Wav2Vec2Model

    from forensix.audio.io import load_audio
    torch.set_num_threads(6)
    m = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base", revision=W2V_REV).eval()
    out = {}
    for i, p in enumerate(paths):
        w = load_audio(str(p), 16000)
        x = torch.from_numpy((w - w.mean()) / (w.std() + 1e-7))[None].float()
        with torch.no_grad():
            out[p.stem] = m(x, output_hidden_states=True).hidden_states[L][0].mean(0).numpy()
        if i % 100 == 0:
            print("librispeech", i, len(paths), flush=True)
    return out


def main(vpath, ls_root, out):
    V = np.load(vpath, allow_pickle=True).item()
    by = {}
    for k in sorted(V):
        by.setdefault(V[k]["spk"], []).append(k)
    spks = [s for s in sorted(by) if any(V[k]["label"] == 1 for k in by[s])]
    B = [s for i, s in enumerate(spks) if i % 2 == 1]
    vec = lambda keys: np.stack([V[k]["mean"][L] for k in keys]).astype(np.float32)  # noqa: E731
    reals = {s: [k for k in by[s] if V[k]["label"] == 0] for s in spks}

    def run(ref_of):
        y, s, g = [], [], []
        for spk in B:
            real = reals[spk]; fake = [k for k in by[spk] if V[k]["label"] == 1]
            ne = min(10, (len(real) + 1) // 2); test = real[ne:] + fake
            s += list(knn_dist(vec(test), vec(ref_of(spk, real[:ne]))))
            y += [0] * (len(real) - ne) + [1] * len(fake); g += [spk] * len(test)
        return np.array(y), np.array(s), np.array(g)

    res = {}
    y, s_own, g = run(lambda spk, enroll: enroll)
    res["own_reference"] = report(y, s_own, g)
    nxt = {spk: spks[(spks.index(spk) + 1) % len(spks)] for spk in B}
    y, s, g = run(lambda spk, enroll: reals[nxt[spk]][:10])
    res["wrong_person_reference"] = report(y, s, g)
    others = lambda spk: [o for o in spks if o != spk][:5]  # noqa: E731
    y, s, g = run(lambda spk, enroll: [k for o in others(spk) for k in reals[o][:10]])
    res["pooled_other_people_reference"] = report(y, s, g)
    thr = float(np.quantile(s_own[y == 0], 0.95))
    res["threshold_5pct_fa_on_asvspoof_B"] = round(thr, 5)

    # (c) LibriSpeech sessions, the benchmark's plan
    plan = {}
    for spk in sorted(Path(ls_root).iterdir(), key=lambda p: p.name)[1::2]:
        ch = sorted((sorted(c.glob("*.flac")) for c in spk.iterdir() if c.is_dir()), key=len, reverse=True)
        if len(ch) >= 2 and len(ch[0]) >= 12:
            plan[spk.name] = (ch[0][:10], ch[0][10:20], ch[1][:20])
    cache = Path(out).with_name("librispeech_w2v_L3.npy")
    if cache.exists():
        M = np.load(cache, allow_pickle=True).item()
    else:
        M = w2v_means([f for parts in plan.values() for grp in parts for f in grp]); np.save(cache, M, allow_pickle=True)
    same, other = [], []
    for enroll, a, b in plan.values():
        R = np.stack([M[f.stem] for f in enroll])
        same += list(knn_dist(np.stack([M[f.stem] for f in a]), R)); other += list(knn_dist(np.stack([M[f.stem] for f in b]), R))
    same, other = np.array(same), np.array(other)
    res["librispeech_sessions"] = {
        "speakers": len(plan), "n_same": len(same), "n_other": len(other),
        "false_alarms_same_session": round(float(np.mean(same > thr)), 3),
        "false_alarms_other_session": round(float(np.mean(other > thr)), 3),
        "auc_other_vs_same_session": round(float(roc_auc_score(np.r_[np.zeros(len(same)), np.ones(len(other))], np.r_[same, other])), 3),
        "median_distance": {"asvspoof_real": round(float(np.median(s_own[y == 0])), 5), "asvspoof_fake": round(float(np.median(s_own[y == 1])), 5),
                            "librispeech_same": round(float(np.median(same)), 5), "librispeech_other": round(float(np.median(other)), 5)}}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
