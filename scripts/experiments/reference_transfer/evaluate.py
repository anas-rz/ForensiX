"""Reference-transfer experiment: do self-supervised features beside the identity encoder help a
reference-based detector? (method fixed before results; see README.md)

People are split in two halves by id (A: even position, B: odd position). Variants (layer, clip vs
frame/patch level) are chosen on A only; B is the held-out report. Fusion adds per-person z-scores
(against out-of-fold scores of the person's enrollment media) of the identity score and the chosen
self-supervised score.

    python evaluate.py voice VOICE.npy ECAPA_CACHE.npy OUT.json
    python evaluate.py faces FACES.npy OUT.json
"""

import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score


def unit(x):
    x = np.asarray(x, np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def boot(y, s, g, n=2000):
    rng = np.random.default_rng(0); G = np.unique(g); idx = {k: np.where(g == k)[0] for k in G}; out = []
    for _ in range(n):
        p = np.concatenate([idx[k] for k in rng.choice(G, len(G))])
        if len(set(y[p])) == 2:
            out.append(roc_auc_score(y[p], s[p]))
    return [round(float(v), 3) for v in np.percentile(out, [2.5, 97.5])]


def report(y, s, g):
    y, s, g = map(np.asarray, (y, s, g))
    t5 = np.quantile(s[y == 0], 0.95)
    return {"auc": round(float(roc_auc_score(y, s)), 3), "ci95": boot(y, s, g),
            "caught_at_5pct_fa": round(float(np.mean(s[y == 1] > t5)), 3), "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum())}


def knn_dist(Q, R, k=3):
    """1 - mean of the k largest cosines of each row of Q to the rows of R."""
    S = unit(Q) @ unit(R).T
    k = min(k, S.shape[1])
    return 1 - np.sort(S, 1)[:, -k:].mean(1)


def nn_top(Qf, Rf, top=0.1):
    """Frame/patch level: each query frame's cosine distance to its nearest reference frame; mean of the worst `top`."""
    d = 1 - (unit(Qf) @ unit(Rf).T).max(1)
    d = np.sort(d)[::-1]
    return float(d[: max(1, int(len(d) * top))].mean())


def zfuse(parts):
    """Sum of per-person z-scores; parts: list of (oof_scores, test_scores)."""
    return sum((t - o.mean()) / (o.std() + 1e-8) for o, t in parts)


# ================================================================ voice
def voice(vpath, epath, out):
    V = np.load(vpath, allow_pickle=True).item(); EC = np.load(epath, allow_pickle=True).item()
    by = {}
    for k in sorted(V):
        by.setdefault(V[k]["spk"], []).append(k)
    spks = [s for s in sorted(by) if any(V[k]["label"] == 1 for k in by[s])]
    half = {s: "AB"[i % 2] for i, s in enumerate(spks)}
    methods = ["ecapa"] + [f"utt-L{L}" for L in range(13)] + [f"frame-L{L}" for L in (3, 6, 9)]

    def score(method, enroll, test):
        if method == "ecapa":
            c = unit(np.concatenate([EC[k]["emb"] for k in enroll]).mean(0))
            return np.array([1 - float(np.median(unit(EC[k]["emb"]) @ c)) for k in test])
        if method.startswith("utt"):
            L = int(method.split("L")[1])
            return knn_dist(np.stack([V[k]["mean"][L] for k in test]), np.stack([V[k]["mean"][L] for k in enroll]))
        L = int(method.split("L")[1])
        R = np.concatenate([V[k]["frames"][L] for k in enroll])
        return np.array([nn_top(V[k]["frames"][L], R) for k in test])

    rows = {m: {"y": [], "s": [], "g": [], "oof": [], "att": [], "half": []} for m in methods}
    for spk in spks:
        real = [k for k in by[spk] if V[k]["label"] == 0]; fake = [k for k in by[spk] if V[k]["label"] == 1]
        ne = min(10, (len(real) + 1) // 2); enroll, test = real[:ne], real[ne:] + fake
        for m in methods:
            oof = np.array([score(m, [e for e in enroll if e != x], [x])[0] for x in enroll])   # leave one clip out
            s = score(m, enroll, test)
            r = rows[m]; r["y"] += [0] * (len(real) - ne) + [1] * len(fake); r["s"].append(s); r["oof"].append(oof)
            r["g"] += [spk] * len(test); r["att"] += [V[k]["attack"] for k in test]; r["half"] += [half[spk]] * len(test)
        print("voice", spk, flush=True)
    res = {"split": {h: sum(1 for s in spks if half[s] == h) for h in "AB"}, "all_variants": {}}
    y = np.array(rows["ecapa"]["y"]); g = np.array(rows["ecapa"]["g"]); hv = np.array(rows["ecapa"]["half"]); att = np.array(rows["ecapa"]["att"])
    S = {m: np.concatenate(rows[m]["s"]) for m in methods}
    for m in methods:
        res["all_variants"][m] = {h: report(y[hv == h], S[m][hv == h], g[hv == h]) for h in "AB"}
    ssl = [m for m in methods if m != "ecapa"]
    best = max(ssl, key=lambda m: res["all_variants"][m]["A"]["auc"])
    res["chosen_on_A"] = best
    fused = np.concatenate([zfuse([(rows["ecapa"]["oof"][i], rows["ecapa"]["s"][i]), (rows[best]["oof"][i], rows[best]["s"][i])])
                            for i in range(len(spks))])
    res["held_out_B"] = {"ecapa": report(y[hv == "B"], S["ecapa"][hv == "B"], g[hv == "B"]),
                         best: report(y[hv == "B"], S[best][hv == "B"], g[hv == "B"]),
                         f"ecapa+{best}": report(y[hv == "B"], fused[hv == "B"], g[hv == "B"])}
    res["all_people"] = {"ecapa": report(y, S["ecapa"], g), best: report(y, S[best], g), f"ecapa+{best}": report(y, fused, g)}
    by_att = {}
    for name, sc in (("ecapa", S["ecapa"]), (f"ecapa+{best}", fused)):
        t5 = np.quantile(sc[(y == 0) & (hv == "B")], 0.95)
        by_att[name] = {a: round(float(np.mean(sc[(att == a) & (hv == "B")] > t5)), 2) for a in sorted(set(att) - {"-"})}
    res["held_out_B_by_attack_caught_at_5pct_fa"] = by_att
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "all_variants"}, indent=1))
    print("variants (A / B AUC):", {m: (v["A"]["auc"], v["B"]["auc"]) for m, v in res["all_variants"].items()})


# ================================================================ faces
def faces(fpath, out):
    F = np.load(fpath, allow_pickle=True).item()
    pids = sorted(p for k, p in F if k == "real" and F[("real", p)] is not None and F.get(("fake", p)) is not None
                  and len(F[("real", p)]["sface"]) >= 20)
    half = {p: "AB"[i % 2] for i, p in enumerate(pids)}
    methods = ["sface", "dino-cls", "dino-patch"]

    def frame_scores(m, d_enroll, enroll_idx, d_test, test_idx):
        """Per-frame scores of test frames (indices into d_test) against enrollment frames of d_enroll."""
        if m == "sface":
            c = unit(d_enroll["sface"][enroll_idx].mean(0)); return 1 - unit(d_test["sface"][test_idx]) @ c
        if m == "dino-cls":
            return knn_dist(d_test["cls"][test_idx], d_enroll["cls"][enroll_idx])
        pe = {f: i for i, f in enumerate(d_enroll["patch_idx"])}; pt = {f: i for i, f in enumerate(d_test["patch_idx"])}
        mem_frames = [pe[f] for f in enroll_idx if f in pe][:30]
        R = d_enroll["patches"][mem_frames].reshape(-1, d_enroll["patches"].shape[-1])
        return np.array([nn_top(d_test["patches"][pt[f]], R, top=0.05) for f in test_idx if f in pt])

    rows = {m: {"clip_y": [], "clip_s": [], "clip_g": [], "oof": [], "half": []} for m in methods}
    for pid in pids:
        R, Fk = F[("real", pid)], F[("fake", pid)]; n = len(R["sface"])
        enroll = np.arange(n // 2); treal = np.arange(int(0.6 * n), n); tfake = np.arange(len(Fk["sface"]))
        blocks = np.array_split(enroll, 3)
        for m in methods:
            oof = np.array([float(np.median(frame_scores(m, R, np.setdiff1d(enroll, b), R, b))) for b in blocks
                            if len(frame_scores(m, R, np.setdiff1d(enroll, b), R, b))])
            sr = float(np.median(frame_scores(m, R, enroll, R, treal))); sf = float(np.median(frame_scores(m, R, enroll, Fk, tfake)))
            r = rows[m]; r["clip_y"] += [0, 1]; r["clip_s"].append(np.array([sr, sf])); r["clip_g"] += [pid, pid]; r["oof"].append(oof); r["half"] += [half[pid]] * 2
        print("faces", pid, flush=True)
    y = np.array(rows["sface"]["clip_y"]); g = np.array(rows["sface"]["clip_g"]); hv = np.array(rows["sface"]["half"])
    S = {m: np.concatenate(rows[m]["clip_s"]) for m in methods}
    res = {"split": {h: sum(1 for p in pids if half[p] == h) for h in "AB"},
           "all_variants": {m: {h: report(y[hv == h], S[m][hv == h], g[hv == h]) for h in "AB"} for m in methods}}
    best = max(["dino-cls", "dino-patch"], key=lambda m: res["all_variants"][m]["A"]["auc"])
    res["chosen_on_A"] = best
    fused = np.concatenate([zfuse([(rows["sface"]["oof"][i], rows["sface"]["clip_s"][i]), (rows[best]["oof"][i], rows[best]["clip_s"][i])])
                            for i in range(len(pids))])
    res["held_out_B"] = {"sface": report(y[hv == "B"], S["sface"][hv == "B"], g[hv == "B"]), best: report(y[hv == "B"], S[best][hv == "B"], g[hv == "B"]),
                         f"sface+{best}": report(y[hv == "B"], fused[hv == "B"], g[hv == "B"])}
    res["all_people"] = {"sface": report(y, S["sface"], g), best: report(y, S[best], g), f"sface+{best}": report(y, fused, g)}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"voice": voice, "faces": faces}[sys.argv[1]](*sys.argv[2:])
