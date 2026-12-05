"""Command line for distribution monitoring.

    python -m forensix.monitoring reference commfor --dataset train_sample.zip --out refs/commfor.npz
    python -m forensix.monitoring drift --store predictions.db --model commfor --reference refs/commfor.npz --days 7
    python -m forensix.monitoring timeline --store predictions.db --model commfor
    python -m forensix.monitoring queue --store predictions.db --model commfor -n 50
    python -m forensix.monitoring label --store predictions.db --sha256 <hash> --truth fake
    python -m forensix.monitoring merge --into all.db /data/monitor/*.db

``drift`` exits with status 3 when the severity is ``shift`` (2 for ``warning``), so a scheduler can act on it.
"""

import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m forensix.monitoring", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("reference", help="fit a model version's reference profile from representative media")
    r.add_argument("model")
    r.add_argument("--dataset", required=True, help="ForensiX dataset folder or ZIP (what the model was trained/calibrated on)")
    r.add_argument("--out", required=True)
    r.add_argument("--weights", help="fine-tuned checkpoint to profile instead of the registered weights")
    r.add_argument("--version")
    r.add_argument("--device", default="cpu")
    r.add_argument("--max-items", type=int, default=2000)

    d = sub.add_parser("drift", help="test the last days of predictions against the reference")
    d.add_argument("--store", required=True)
    d.add_argument("--model", required=True)
    d.add_argument("--reference", required=True)
    d.add_argument("--days", type=float, default=7)
    d.add_argument("--version")
    d.add_argument("--level", type=float, default=0.01)

    t = sub.add_parser("timeline", help="per-week volume, flag rate, novelty rate, accuracy and drift")
    t.add_argument("--store", required=True)
    t.add_argument("--model", required=True)
    t.add_argument("--bucket-days", type=float, default=7)

    q = sub.add_parser("queue", help="unlabelled inputs most worth labelling (most novel, least certain)")
    q.add_argument("--store", required=True)
    q.add_argument("--model", required=True)
    q.add_argument("-n", type=int, default=50)

    mg = sub.add_parser("merge", help="combine per-replica stores into one (before the weekly check)")
    mg.add_argument("--into", required=True)
    mg.add_argument("sources", nargs="+")

    lb = sub.add_parser("label", help="record ground truth for a file's predictions")
    lb.add_argument("--store", required=True)
    lb.add_argument("--sha256", required=True)
    lb.add_argument("--truth", required=True, choices=["real", "fake"])
    lb.add_argument("--source", default="analyst")

    a = ap.parse_args(argv)
    from forensix.monitoring import PredictionStore, check_drift, fit_reference, merge_stores

    if a.cmd == "reference":
        ref, prof = fit_reference(a.model, dataset=a.dataset, version=a.version, device=a.device,
                                  max_items=a.max_items, **({"weights_path": a.weights} if a.weights else {}))
        ref.save(a.out)
        print(json.dumps(ref.summary() | {"skipped": len(prof["skipped"])}, indent=2))
    elif a.cmd == "drift":
        rep = check_drift(a.store, a.model, a.reference, a.days, version=a.version, level=a.level)
        print(json.dumps(rep, indent=2, default=float))
        sys.exit({"shift": 3, "warning": 2}.get(rep["severity"], 0))
    elif a.cmd == "timeline":
        for row in PredictionStore(a.store).timeline(a.model, a.bucket_days):
            print(json.dumps(row))
    elif a.cmd == "queue":
        for row in PredictionStore(a.store).labelling_queue(a.model, a.n):
            print(json.dumps(row))
    elif a.cmd == "merge":
        print(f"{merge_stores(a.sources, a.into)} predictions added to {a.into}")
    elif a.cmd == "label":
        n = PredictionStore(a.store).set_truth(a.truth, sha256=a.sha256, source=a.source)
        print(f"{n} predictions labelled {a.truth}")


if __name__ == "__main__":
    main()
