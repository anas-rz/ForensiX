"""Versioned model registry on the Hugging Face Hub (or a local folder): every retrained or recalibrated
model version, with its evidence, and which version serves.

A version is everything needed to reproduce a model's decisions: the fine-tuned weights (a
``forensix.finetune`` checkpoint, usually only the changed tensors; absent when the version only
recalibrates), the calibration table, the reference profile for drift monitoring, and the lifecycle
report that justified it. Versions are immutable; *stages* are movable pointers:

- ``candidate``: the newest version, pushed but not yet trusted;
- ``production``: what ``ModelHub.load(model)`` serves;
- ``previous``: the production version before the last promotion, so :meth:`ModelHub.rollback` is one call.

Repository layout (one repo holds many models)::

    <model>/stages.json                      {"production": "v3", "previous": "v2", "candidate": "v4", "history": [...]}
    <model>/versions/v3/manifest.json        files + SHA-256, metrics, parent version, action, created
    <model>/versions/v3/weights.safetensors  (optional) fine-tune checkpoint
    <model>/versions/v3/calibration.json     (optional)
    <model>/versions/v3/reference.npz        (optional)
    <model>/versions/v3/report.json          (optional) lifecycle report
    <model>/README.md                        model card: versions and stages

Use::

    hub = ModelHub("hf://your-org/forensix-models")          # HF_TOKEN in the environment for private repos
    det = hub.load("commfor", device="cuda")                  # production weights + calibration
    hub.rollback("commfor", reason="false alarms on new phone photos")

    # or straight from forensix.load
    det = forensix.load("commfor", hub="hf://your-org/forensix-models", version="production")

``ModelHub("/srv/forensix-models")`` (a local folder) works the same, for tests and air-gapped sites.
Downloads are checked against the SHA-256 in the version's manifest. Base weights still come from
their registered sources (``forensix.download``); a version stores what changed.

Command line: ``python -m forensix.modelhub list|stages|promote|rollback|pull ...``.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

ROLES = {"weights": "weights.safetensors", "calibration": "calibration.json", "reference": "reference.npz",
         "probabilistic": "probabilistic.zip", "report": "report.json"}
STAGES = ("candidate", "production", "previous")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# -- storage backends -----------------------------------------------------------------------------

class LocalBackend:
    """A folder laid out like the Hub repository."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)

    def read(self, path: str) -> bytes | None:
        p = self.root / path
        return p.read_bytes() if p.exists() else None

    def download(self, path: str) -> Path:
        p = self.root / path
        if not p.exists():
            raise FileNotFoundError(path)
        return p

    def list(self, prefix: str) -> list[str]:
        base = self.root / prefix
        if not base.exists():
            return []
        return sorted(p.relative_to(self.root).as_posix() for p in base.rglob("*") if p.is_file())

    def commit(self, files: dict[str, Path | bytes], message: str) -> None:
        for path, src in files.items():
            dest = self.root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".tmp")
            tmp.write_bytes(src if isinstance(src, bytes) else Path(src).read_bytes())
            os.replace(tmp, dest)


class HFBackend:
    """A Hugging Face Hub model repository (created private on first push). Token: ``token`` or ``HF_TOKEN``."""

    def __init__(self, repo_id: str, token: str | None = None, private: bool = True, revision: str = "main"):
        from huggingface_hub import HfApi

        self.repo_id, self.revision, self.private = repo_id, revision, private
        self.token = token or os.environ.get("HF_TOKEN")
        self.api = HfApi(token=self.token)
        self._created = False

    def _ensure(self):
        if not self._created:
            self.api.create_repo(self.repo_id, private=self.private, exist_ok=True)
            self._created = True

    def read(self, path: str) -> bytes | None:
        from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

        try:
            return self.download(path, fresh=True).read_bytes()
        except (EntryNotFoundError, RepositoryNotFoundError, FileNotFoundError):
            return None

    def download(self, path: str, fresh: bool = False) -> Path:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(self.repo_id, path, revision=self.revision, token=self.token,
                                    force_download=fresh))

    def list(self, prefix: str) -> list[str]:
        from huggingface_hub.utils import RepositoryNotFoundError

        try:
            files = self.api.list_repo_files(self.repo_id, revision=self.revision)
        except RepositoryNotFoundError:
            return []
        return sorted(f for f in files if f.startswith(prefix))

    def commit(self, files: dict[str, Path | bytes], message: str) -> None:
        from huggingface_hub import CommitOperationAdd

        self._ensure()
        ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=io.BytesIO(s) if isinstance(s, bytes) else str(s))
               for p, s in files.items()]
        self.api.create_commit(self.repo_id, operations=ops, commit_message=message, revision=self.revision)


def backend_for(location: str, token: str | None = None, private: bool = True):
    """``hf://org/repo`` (or ``org/repo`` when no such local folder exists) -> Hub; anything else -> folder."""
    if location.startswith("hf://"):
        return HFBackend(location[5:], token, private)
    if location.startswith("file://"):
        return LocalBackend(location[7:])
    if location.count("/") == 1 and not location.startswith((".", "/", "~")) and not Path(location).exists():
        return HFBackend(location, token, private)
    return LocalBackend(location)


# -- the registry ---------------------------------------------------------------------------------

class ModelHub:
    def __init__(self, location: str, token: str | None = None, private: bool = True):
        self.location = location
        self.backend = backend_for(location, token, private)

    # reading
    def _json(self, path: str) -> dict | None:
        raw = self.backend.read(path)
        return json.loads(raw) if raw else None

    def stages(self, model: str) -> dict:
        return self._json(f"{model}/stages.json") or {"history": []}

    def versions(self, model: str) -> list[dict]:
        names = {p.split("/")[2] for p in self.backend.list(f"{model}/versions/") if p.endswith("manifest.json")}
        out = [self._json(f"{model}/versions/{v}/manifest.json") for v in names]
        return sorted((m for m in out if m), key=lambda m: int(m["version"][1:]))

    def manifest(self, model: str, version: str) -> dict:
        m = self._json(f"{model}/versions/{version}/manifest.json")
        if m is None:
            raise KeyError(f"{model} has no version {version} in {self.location}")
        return m

    def resolve(self, model: str, version: str = "production") -> str | None:
        """A version name (``v3``) from a version or a stage name; None if the stage is unset."""
        if version in STAGES:
            return self.stages(model).get(version)
        return version

    def pull(self, model: str, version: str = "production") -> dict:
        """Download a version's files (checked against the manifest's SHA-256): ``{"version", "manifest",
        role: Path, ...}``. ``{}`` when ``version`` is a stage that isn't set (serve the base model)."""
        v = self.resolve(model, version)
        if v is None:
            return {}
        manifest = self.manifest(model, v)
        out = {"version": v, "manifest": manifest}
        for role, info in manifest["files"].items():
            path = self.backend.download(f"{model}/versions/{v}/{info['name']}")
            if _sha256(path) != info["sha256"]:
                raise RuntimeError(f"{model} {v} {info['name']}: SHA-256 mismatch, refusing to use it")
            out[role] = path
        return out

    def load(self, model: str, version: str = "production", device: str = "cpu", probabilistic: bool = False,
             **options):
        """Load a version as a detector: its weights (or the base weights) with its calibration applied.
        The detector gets ``hub_version`` and ``hub_files`` attributes (the reference is in ``hub_files``).
        ``probabilistic=True``: the version's probabilistic head decides (:mod:`forensix.probabilistic`)."""
        import forensix

        files = self.pull(model, version)
        if probabilistic and "probabilistic" not in files:
            raise ValueError(f"{model} {files.get('version', 'base')} has no probabilistic head")
        det = forensix.load(model, device=device, weights_path=files.get("weights"),
                            calibration=None if probabilistic else files.get("calibration"), **options)
        if probabilistic:
            from forensix.probabilistic import load as load_head

            det = load_head(files["probabilistic"], detector=det)
        det.hub_version = files.get("version", "base")
        det.hub_files = {k: v for k, v in files.items() if isinstance(v, Path)}
        return det

    # writing
    def push(self, model: str, weights=None, calibration=None, reference=None, report: dict | None = None,
             parent: str | None = None, action: str = "", metrics: dict | None = None, notes: str = "",
             stage: str | None = "candidate", probabilistic=None) -> str:
        """Upload a new immutable version and (by default) point ``candidate`` at it. Returns ``vN``."""
        existing = [int(m["version"][1:]) for m in self.versions(model)]
        version = f"v{max(existing, default=0) + 1}"
        files, entries = {}, {}
        for role, src in (("weights", weights), ("calibration", calibration), ("reference", reference),
                          ("probabilistic", probabilistic)):
            if src is None:
                continue
            src = Path(src)
            name = ROLES[role]
            files[f"{model}/versions/{version}/{name}"] = src
            entries[role] = {"name": name, "sha256": _sha256(src), "bytes": src.stat().st_size}
        if report is not None:
            raw = json.dumps(report, indent=2, default=str).encode()
            files[f"{model}/versions/{version}/report.json"] = raw
            entries["report"] = {"name": "report.json", "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        from forensix.registry import get_spec

        spec = get_spec(model)
        manifest = {"format": "forensix-modelhub/1", "model": model, "version": version, "parent": parent,
                    "action": action, "created": _now(), "metrics": metrics or {}, "notes": notes,
                    "base_weights_sha256": spec.weights.sha256 if spec.weights else None,
                    "license": spec.license, "files": entries}
        files[f"{model}/versions/{version}/manifest.json"] = json.dumps(manifest, indent=2).encode()
        stages = self.stages(model)
        if stage:
            stages = self._move(stages, stage, version, f"pushed ({action})" if action else "pushed")
            files[f"{model}/stages.json"] = json.dumps(stages, indent=2).encode()
        files[f"{model}/README.md"] = self._card(model, self.versions(model) + [manifest], stages).encode()
        self.backend.commit(files, f"{model} {version}: {action or 'new version'}")
        return version

    @staticmethod
    def _move(stages: dict, stage: str, version: str, reason: str) -> dict:
        stages = dict(stages)
        if stage == "production" and stages.get("production") and stages["production"] != version:
            stages["previous"] = stages["production"]
        stages[stage] = version
        stages.setdefault("history", []).append({"time": _now(), "stage": stage, "version": version, "reason": reason})
        return stages

    def promote(self, model: str, version: str, stage: str = "production", reason: str = "") -> dict:
        """Point ``stage`` at ``version`` (the old production version becomes ``previous``)."""
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        v = self.resolve(model, version)
        self.manifest(model, v)   # must exist
        stages = self._move(self.stages(model), stage, v, reason or "promoted")
        self.backend.commit({f"{model}/stages.json": json.dumps(stages, indent=2).encode(),
                             f"{model}/README.md": self._card(model, self.versions(model), stages).encode()},
                            f"{model}: {stage} -> {v}")
        return stages

    def rollback(self, model: str, reason: str = "rollback") -> dict:
        """Serve the previous production version again."""
        prev = self.stages(model).get("previous")
        if not prev:
            raise RuntimeError(f"{model} has no previous production version to roll back to")
        return self.promote(model, prev, "production", reason)

    @staticmethod
    def _card(model: str, versions: list[dict], stages: dict) -> str:
        lines = [f"# ForensiX `{model}`: model versions", "",
                 "Managed by `forensix.modelhub`; load with `forensix.load(\"" + model + "\", hub=..., version=\"production\")`.",
                 "", "| Stage | Version |", "|---|---|"]
        lines += [f"| {s} | {stages.get(s, '-')} |" for s in STAGES]
        lines += ["", "| Version | Created | Action | Parent | Key metrics |", "|---|---|---|---|---|"]
        for m in sorted(versions, key=lambda m: -int(m["version"][1:])):
            met = ", ".join(f"{k} {v}" for k, v in list((m.get("metrics") or {}).items())[:4])
            lines.append(f"| {m['version']} | {m['created']} | {m.get('action', '')} | {m.get('parent') or '-'} | {met} |")
        return "\n".join(lines) + "\n"


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m forensix.modelhub", description="ForensiX model versions on the HF Hub")
    ap.add_argument("hub", help="hf://org/repo or a local folder")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("list", "stages"):
        sub.add_parser(name).add_argument("model")
    p = sub.add_parser("promote")
    p.add_argument("model"); p.add_argument("version"); p.add_argument("--stage", default="production")
    p.add_argument("--reason", default="")
    r = sub.add_parser("rollback")
    r.add_argument("model"); r.add_argument("--reason", default="rollback")
    pl = sub.add_parser("pull")
    pl.add_argument("model"); pl.add_argument("--version", default="production")
    a = ap.parse_args(argv)
    hub = ModelHub(a.hub)
    if a.cmd == "list":
        for m in hub.versions(a.model):
            print(json.dumps({k: m[k] for k in ("version", "created", "action", "parent", "metrics")}))
    elif a.cmd == "stages":
        print(json.dumps(hub.stages(a.model), indent=2))
    elif a.cmd == "promote":
        print(json.dumps(hub.promote(a.model, a.version, a.stage, a.reason), indent=2))
    elif a.cmd == "rollback":
        print(json.dumps(hub.rollback(a.model, a.reason), indent=2))
    elif a.cmd == "pull":
        files = hub.pull(a.model, a.version)
        print(json.dumps({k: str(v) for k, v in files.items() if k != "manifest"}, indent=2))


if __name__ == "__main__":
    main()
