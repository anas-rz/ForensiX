import numpy as np
from scipy.stats import rankdata


def compute_eer(fake_scores: np.ndarray, real_scores: np.ndarray) -> tuple[float, float]:
    """Equal error rate and its threshold, where higher score = more likely fake.

    Returns ``(eer, threshold)`` with ``eer`` in [0, 1]. Follows the ASVspoof
    evaluation code (bona fide as the target class) so numbers are directly
    comparable with published results, including tie-breaking.
    """
    # ASVspoof convention: target = bona fide, higher score = more likely bona fide
    target = -np.asarray(real_scores, dtype=np.float64)
    nontarget = -np.asarray(fake_scores, dtype=np.float64)
    if target.size == 0 or nontarget.size == 0:
        raise ValueError("Need at least one fake and one real score")

    scores = np.concatenate([target, nontarget])
    labels = np.concatenate([np.ones(target.size), np.zeros(nontarget.size)])
    order = np.argsort(scores, kind="mergesort")
    labels = labels[order]

    tar_below = np.cumsum(labels)
    nontar_above = nontarget.size - (np.arange(1, scores.size + 1) - tar_below)
    frr = np.concatenate([[0], tar_below / target.size])
    far = np.concatenate([[1], nontar_above / nontarget.size])
    thresholds = np.concatenate([[scores[order[0]] - 0.001], scores[order]])

    i = int(np.argmin(np.abs(frr - far)))
    return float((frr[i] + far[i]) / 2), float(-thresholds[i])


def _binary_scores(fake_scores, real_scores) -> tuple[np.ndarray, np.ndarray]:
    fake_scores = np.asarray(fake_scores, dtype=np.float64)
    real_scores = np.asarray(real_scores, dtype=np.float64)
    if fake_scores.size == 0 or real_scores.size == 0:
        raise ValueError("Need at least one fake and one real score")
    scores = np.concatenate([fake_scores, real_scores])
    is_fake = np.concatenate([np.ones(fake_scores.size), np.zeros(real_scores.size)])
    return scores, is_fake


def roc_auc(fake_scores, real_scores) -> float:
    """Area under the ROC curve (fake = positive), ties counted as 1/2."""
    scores, is_fake = _binary_scores(fake_scores, real_scores)
    # Mann-Whitney U with average ranks for ties
    ranks = rankdata(scores)
    n_fake = is_fake.sum()
    n_real = is_fake.size - n_fake
    u = ranks[is_fake == 1].sum() - n_fake * (n_fake + 1) / 2
    return float(u / (n_fake * n_real))


def average_precision(fake_scores, real_scores) -> float:
    """Average precision (fake = positive), same definition as scikit-learn:
    sum over thresholds of (recall_n - recall_{n-1}) * precision_n."""
    scores, is_fake = _binary_scores(fake_scores, real_scores)
    order = np.argsort(-scores, kind="mergesort")
    scores, is_fake = scores[order], is_fake[order]
    # one point per distinct threshold
    last = np.r_[np.diff(scores) != 0, True]
    tp = np.cumsum(is_fake)[last]
    fp = np.cumsum(1 - is_fake)[last]
    precision = tp / (tp + fp)
    recall = tp / is_fake.sum()
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def bpcer_at_apcer(
    fake_scores,
    real_scores,
    target_apcer: float = 0.05,
    attack_labels=None,
) -> tuple[float, float]:
    """Lowest BPCER achievable while keeping ISO/IEC 30107-3 APCER <= ``target_apcer``.

    Returns ``(bpcer, threshold)`` where higher score = more likely fake/attack.
    """
    fake = np.asarray(fake_scores, dtype=np.float64)
    real = np.asarray(real_scores, dtype=np.float64)
    if fake.size == 0 or real.size == 0:
        raise ValueError("Need at least one fake and one real score")
    if not (0.0 <= target_apcer <= 1.0):
        raise ValueError(f"target_apcer must be in [0, 1], got {target_apcer}")

    # Higher threshold -> lower BPCER (fewer reals flagged), higher APCER (more fakes missed).
    # So we want the LARGEST threshold whose APCER <= target_apcer.
    if attack_labels is None:
        groups = [fake]
    else:
        labels = np.asarray(attack_labels)
        if labels.shape[0] != fake.shape[0]:
            raise ValueError("attack_labels must have the same length as fake_scores")
        groups = [fake[labels == g] for g in np.unique(labels)]

    # For each attack group, find the largest threshold t_g where mean(group < t_g) <= target_apcer
    t_caps = []
    for g in groups:
        s = np.sort(g)
        # Number of items strictly below t must be <= floor(target_apcer * len(s))
        max_missed = int(np.floor(target_apcer * s.size + 1e-12))
        if max_missed >= s.size:
            t_caps.append(float(np.inf))
        else:
            # At t = s[max_missed], at most max_missed elements are strictly < t
            t_caps.append(float(s[max_missed]))
    thr = min(t_caps)
    if np.isinf(thr):
        thr = float(max(fake.max(), real.max()) + 1e-6)
    bpcer = float(np.mean(real >= thr))
    return bpcer, thr


def pad_metrics(
    fake_scores,
    real_scores,
    threshold: float = 0.5,
    attack_labels=None,
) -> dict:
    """ISO/IEC 30107-3 Presentation Attack Detection (PAD) metrics.

    Higher score = more likely fake / attack; classified as attack when ``score >= threshold``.

    - **APCER**: Attack Presentation Classification Error Rate — fraction of attacks accepted as
      bona fide. When ``attack_labels`` are provided (e.g. attack species A07..A19 or print/replay),
      ISO/IEC 30107-3 defines APCER as the **maximum** error rate across all attack species.
    - **BPCER**: Bona Fide Presentation Classification Error Rate — fraction of real items falsely
      flagged as attacks.
    - **ACER**: Average Classification Error Rate, ``(APCER + BPCER) / 2``.
    - **HTER**: Half Total Error Rate, ``(overall_fake_miss_rate + BPCER) / 2``.
    """
    fake = np.asarray(fake_scores, dtype=np.float64)
    real = np.asarray(real_scores, dtype=np.float64)
    if fake.size == 0 or real.size == 0:
        raise ValueError("Need at least one fake and one real score")

    bpcer = float(np.mean(real >= threshold))
    overall_apcer = float(np.mean(fake < threshold))
    apcer_by_attack: dict[str, float] | None = None
    worst_attack: str | None = None

    if attack_labels is not None:
        labels = np.asarray(attack_labels)
        if labels.shape[0] != fake.shape[0]:
            raise ValueError("attack_labels must have the same length as fake_scores")
        apcer_by_attack = {}
        for g in sorted(set(labels.tolist()), key=str):
            mask = labels == g
            apcer_by_attack[str(g)] = round(float(np.mean(fake[mask] < threshold)), 4)
        worst_attack = max(apcer_by_attack, key=apcer_by_attack.__getitem__)
        apcer = float(apcer_by_attack[worst_attack])
    else:
        apcer = overall_apcer

    acer = (apcer + bpcer) / 2.0
    hter = (overall_apcer + bpcer) / 2.0
    bpcer_1, thr_1 = bpcer_at_apcer(fake, real, 0.01, attack_labels=attack_labels)
    bpcer_5, thr_5 = bpcer_at_apcer(fake, real, 0.05, attack_labels=attack_labels)

    out = {
        "standard": "ISO/IEC 30107-3",
        "threshold": float(threshold),
        "apcer": round(apcer, 4),
        "bpcer": round(bpcer, 4),
        "acer": round(acer, 4),
        "hter": round(hter, 4),
        "bpcer_at_apcer_1pct": round(bpcer_1, 4),
        "threshold_at_apcer_1pct": round(thr_1, 6),
        "bpcer_at_apcer_5pct": round(bpcer_5, 4),
        "threshold_at_apcer_5pct": round(thr_5, 6),
        "n_fake": int(fake.size),
        "n_real": int(real.size),
    }
    if apcer_by_attack is not None:
        out["apcer_by_attack"] = apcer_by_attack
        out["worst_attack"] = worst_attack
    return out


def binary_summary(fake_scores, real_scores, threshold: float | None = 0.5, attack_labels=None) -> dict:
    """ROC-AUC, AP and (if ``threshold`` is given) accuracies + ISO/IEC 30107-3 PAD metrics."""
    fake = np.asarray(fake_scores, dtype=np.float64)
    real = np.asarray(real_scores, dtype=np.float64)
    summary = {
        "auc": round(roc_auc(fake, real), 4),
        "ap": round(average_precision(fake, real), 4),
    }
    if threshold is not None:
        real_acc = float(np.mean(real < threshold))
        fake_acc = float(np.mean(fake >= threshold))
        pad = pad_metrics(fake, real, threshold=threshold, attack_labels=attack_labels)
        summary.update(
            balanced_acc=round((real_acc + fake_acc) / 2, 4),
            real_acc=round(real_acc, 4),
            fake_acc=round(fake_acc, 4),
            apcer=pad["apcer"],
            bpcer=pad["bpcer"],
            acer=pad["acer"],
            hter=pad["hter"],
        )
        if "apcer_by_attack" in pad:
            summary["apcer_by_attack"] = pad["apcer_by_attack"]
            summary["worst_attack"] = pad["worst_attack"]
    summary.update(n_fake=int(fake.size), n_real=int(real.size))
    return summary
