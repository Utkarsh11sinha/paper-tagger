"""Model version registry.

Every model folder keeps numbered versions:

    <model>/versions/v1/            model files + version.json (scores, settings, date) + per_tag.csv
    <model>/versions/v2/
    <model>/versions/registry.json  which version is in production + a summary of every version

A newly trained model is always saved as the next version. It becomes the production
version only if it beats the current one on the validation set (micro F1), unless you
ask otherwise. Old versions are kept, so you can always switch back.
"""
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

PROMOTION_METRIC = "micro_f1"   # compared on the validation set
_VERSION_RE = re.compile(r"^v(\d+)$")


def _registry_path(versions_dir: Path) -> Path:
    return versions_dir / "registry.json"


def load_registry(versions_dir: Path) -> dict:
    path = _registry_path(versions_dir)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"production": None, "promotion_metric": f"validation {PROMOTION_METRIC}", "versions": {}}


def save_registry(versions_dir: Path, registry: dict) -> None:
    versions_dir.mkdir(parents=True, exist_ok=True)
    tmp = _registry_path(versions_dir).with_suffix(".tmp")
    tmp.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    tmp.replace(_registry_path(versions_dir))


def list_versions(versions_dir: Path) -> list[str]:
    if not versions_dir.exists():
        return []
    names = [p.name for p in versions_dir.iterdir() if p.is_dir() and _VERSION_RE.match(p.name)]
    return sorted(names, key=lambda n: int(n[1:]))


def next_version(versions_dir: Path) -> str:
    existing = list_versions(versions_dir)
    return f"v{int(existing[-1][1:]) + 1}" if existing else "v1"


def resolve(versions_dir: Path, version: str | None = None) -> Path:
    """Folder of a version: None/"production" = production version, "latest" = newest."""
    if version in (None, "", "production"):
        version = load_registry(versions_dir).get("production")
        if not version:
            raise FileNotFoundError(f"No production version in {versions_dir}. Train the model first.")
    elif version == "latest":
        available = list_versions(versions_dir)
        if not available:
            raise FileNotFoundError(f"No versions in {versions_dir}. Train the model first.")
        version = available[-1]
    path = versions_dir / version
    if not (_VERSION_RE.match(version) and path.is_dir()):
        raise FileNotFoundError(f"Unknown version '{version}'. Available: {', '.join(list_versions(versions_dir)) or 'none'}")
    return path


def version_info(versions_dir: Path, version: str | None = None) -> dict:
    return json.loads((resolve(versions_dir, version) / "version.json").read_text(encoding="utf-8"))


def register(versions_dir: Path, source_dir: Path, info: dict, promote: str = "if-better") -> tuple[str, bool]:
    """Copy source_dir into a new version folder, write version.json, update the registry.

    info must contain "val_metrics" and "test_metrics" dicts.
    promote: "if-better" (default), "always" or "never".
    Returns (version name, whether it became production).
    """
    if promote not in ("if-better", "always", "never"):
        raise ValueError("promote must be 'if-better', 'always' or 'never'")
    name = next_version(versions_dir)
    dest = versions_dir / name
    shutil.copytree(source_dir, dest)
    info = {"version": name, "created": datetime.now().isoformat(timespec="seconds"), **info}
    (dest / "version.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    registry = load_registry(versions_dir)
    current = registry.get("production")
    new_score = info["val_metrics"][PROMOTION_METRIC]
    # Compare with the exact score in the production version's own version.json.
    cur_score = version_info(versions_dir, current)["val_metrics"][PROMOTION_METRIC] if current else None
    promoted = promote == "always" or (promote == "if-better" and (cur_score is None or new_score > cur_score))

    registry["versions"][name] = {
        "created": info["created"],
        f"val_{PROMOTION_METRIC}": round(new_score, 6),
        f"test_{PROMOTION_METRIC}": round(info["test_metrics"][PROMOTION_METRIC], 6),
        "notes": info.get("notes", ""),
    }
    if promoted:
        registry["production"] = name
    save_registry(versions_dir, registry)
    return name, promoted


def set_production(versions_dir: Path, version: str) -> None:
    resolve(versions_dir, version)  # validates
    registry = load_registry(versions_dir)
    registry["production"] = version
    save_registry(versions_dir, registry)


def describe_promotion(name: str, promoted: bool, versions_dir: Path) -> str:
    registry = load_registry(versions_dir)
    if promoted:
        return f"Saved as {name} and promoted to PRODUCTION."
    key = "dl" if versions_dir.parent.name.startswith("dl") else "ml"
    return (f"Saved as {name}. Production stays {registry['production']} (it scored at least as high on validation). "
            f"To use {name} anyway: python manage_versions.py promote {key} {name}")
