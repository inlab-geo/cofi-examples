"""Versioned numeric comparison policy, shared by every nbtest validation run."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

CONFIG_RELATIVE = Path("tools/nbtest/tolerances.json")
SCHEMA_VERSION = 1
KINDS = ("same_environment", "different_environment")


class ToleranceError(Exception):
    """The tracked tolerance policy is missing or invalid."""


@dataclass(frozen=True)
class NumericTolerance:
    rtol: float
    atol: float
    kind: str
    source: str
    reason: str
    config_sha256: str


@dataclass(frozen=True)
class ToleranceConfig:
    defaults: Dict[str, Dict[str, float]]
    notebooks: Dict[str, Dict[str, Any]]
    sha256: str

    def resolve(self, notebook: str, kind: str) -> NumericTolerance:
        selected = dict(self.defaults[kind])
        entry = self.notebooks.get(notebook)
        source = "repository default"
        reason = ""
        if entry and kind in entry:
            selected.update(entry[kind])
            source = f"notebook override: {notebook}"
            reason = entry["reason"]
        return NumericTolerance(
            rtol=selected["rtol"],
            atol=selected["atol"],
            kind=kind,
            source=source,
            reason=reason,
            config_sha256=self.sha256,
        )


def _unique_pairs(pairs: list[Tuple[str, Any]]) -> Dict[str, Any]:
    value: Dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate key {key!r}")
        value[key] = item
    return value


def _numbers(value: Any, label: str, *, complete: bool) -> Dict[str, float]:
    if not isinstance(value, dict):
        raise ToleranceError(f"{label} must be an object")
    unknown = set(value) - {"rtol", "atol"}
    if unknown:
        raise ToleranceError(f"{label} has unknown field(s): {', '.join(sorted(unknown))}")
    if complete and set(value) != {"rtol", "atol"}:
        raise ToleranceError(f"{label} must specify both rtol and atol")
    if not complete and not value:
        raise ToleranceError(f"{label} must set rtol or atol")
    result = {}
    for name, number in value.items():
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            raise ToleranceError(f"{label}.{name} must be a nonnegative finite number")
        converted = float(number)
        if not math.isfinite(converted) or converted < 0:
            raise ToleranceError(f"{label}.{name} must be a nonnegative finite number")
        result[name] = converted
    return result


def _notebook_key(root: Path, key: str) -> None:
    path = Path(key)
    if (
        path.is_absolute()
        or len(path.parts) != 3
        or ".." in path.parts
        or path.parts[0] not in ("examples", "tutorials")
        or path.parts[1].startswith(".")
        or path.name.startswith(".")
        or path.suffix != ".ipynb"
        or path.name.endswith(".nbtest.ipynb")
        or not (root / path).is_file()
    ):
        raise ToleranceError(f"invalid notebook override path: {key!r}")


def load_tolerances(root: Path) -> ToleranceConfig:
    path = root / CONFIG_RELATIVE
    try:
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_pairs)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ToleranceError(f"cannot read {CONFIG_RELATIVE}: {exc}") from None
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != SCHEMA_VERSION:
        raise ToleranceError(f"{CONFIG_RELATIVE} must use schema_version {SCHEMA_VERSION}")
    unknown = set(data) - {"schema_version", *KINDS, "notebooks"}
    if unknown:
        raise ToleranceError(f"{CONFIG_RELATIVE} has unknown field(s): {', '.join(sorted(unknown))}")
    defaults = {kind: _numbers(data.get(kind), kind, complete=True) for kind in KINDS}
    entries = data.get("notebooks", {})
    if not isinstance(entries, dict):
        raise ToleranceError("notebooks must be an object")
    notebooks = {}
    for key, entry in entries.items():
        if not isinstance(key, str):
            raise ToleranceError("notebook override keys must be paths")
        _notebook_key(root, key)
        if not isinstance(entry, dict):
            raise ToleranceError(f"notebooks.{key} must be an object")
        extra = set(entry) - {"reason", *KINDS}
        if extra:
            raise ToleranceError(f"notebooks.{key} has unknown field(s): {', '.join(sorted(extra))}")
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ToleranceError(f"notebooks.{key} needs a nonempty reason")
        if not any(kind in entry for kind in KINDS):
            raise ToleranceError(f"notebooks.{key} needs a same_environment or different_environment override")
        notebooks[key] = {"reason": reason.strip()}
        for kind in KINDS:
            if kind in entry:
                notebooks[key][kind] = _numbers(entry[kind], f"notebooks.{key}.{kind}", complete=False)
    return ToleranceConfig(defaults, notebooks, hashlib.sha256(raw).hexdigest())
