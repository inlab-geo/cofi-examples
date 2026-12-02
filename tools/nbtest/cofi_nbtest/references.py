"""Small, versioned references for executed notebook outputs."""

import base64
import hashlib
import io
import json
import math
import os
import re
import shutil
import tempfile
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Tuple

import nbformat
from PIL import Image, ImageChops, ImageStat

from cofi_nbtest.discover import staged_path
from cofi_nbtest.environment import fingerprint_components
from cofi_nbtest.fileio import atomic_write_text
from cofi_nbtest.state import sha256_file, utc_now
from cofi_nbtest.tolerances import NumericTolerance, ToleranceConfig

SCHEMA_VERSION = 2
REFERENCE_ROOT = Path("tools/nbtest/references")
WARNING = (
    "Side-effect inspection was not confirmed for this notebook; generated or changed "
    "files may be missing from the report. Review files created by the notebook before "
    "accepting this reference."
)
NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?(?![\w.])")


class ReferenceError(Exception):
    """Reference or staged notebook cannot be trusted or read."""


def _numeric_close(current: float, reference: float, rtol: float, atol: float) -> bool:
    """Use the reference-scaled numpy.isclose rule without importing NumPy."""
    if current == reference:
        return True
    if not math.isfinite(current) or not math.isfinite(reference):
        return False
    return abs(current - reference) <= atol + rtol * abs(reference)


def reference_dir(root: Path, original: Path) -> Path:
    return root / REFERENCE_ROOT / original.relative_to(root).with_suffix("")


def _json(path: Path) -> Dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReferenceError(f"cannot read {path}: {exc}") from None
    if not isinstance(value, dict):
        raise ReferenceError(f"{path} is not a JSON object")
    return value


def _snapshot_digest(files: Dict[str, bytes]) -> str:
    digest = hashlib.sha256()
    for name, content in sorted(files.items()):
        encoded = name.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _snapshot_files(snapshot: Path) -> Dict[str, bytes]:
    try:
        return {path.name: path.read_bytes() for path in snapshot.iterdir() if path.is_file()}
    except OSError as exc:
        raise ReferenceError(f"cannot read reference snapshot {snapshot}: {exc}") from None


def _active_snapshot(folder: Path, metadata: Dict[str, Any]) -> Path:
    snapshot_id = metadata.get("snapshot")
    if not isinstance(snapshot_id, str) or not re.fullmatch(r"[0-9a-f]{64}", snapshot_id):
        raise ReferenceError(f"{folder}: invalid reference snapshot ID")
    snapshot = folder / "snapshots" / snapshot_id
    files = _snapshot_files(snapshot)
    if _snapshot_digest(files) != snapshot_id:
        raise ReferenceError(f"{snapshot}: reference snapshot is incomplete or changed")
    return snapshot


def _staged(root: Path, original: Path, state: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
    relative = original.relative_to(root).as_posix()
    record = state["notebooks"].get(relative)
    if not isinstance(record, dict) or not record.get("staged_sha256"):
        raise ReferenceError(f"{relative}: no trusted staged result; run the notebook first")
    stage = staged_path(original)
    if not stage.is_file() or sha256_file(stage) != record["staged_sha256"]:
        raise ReferenceError(f"{relative}: staged file changed or is missing; inspect it before rerunning")
    if sha256_file(original) != record.get("original_sha256"):
        raise ReferenceError(f"{relative}: original changed since execution; rerun before blessing or validating")
    try:
        notebook = nbformat.read(stage, as_version=4)
    except (OSError, ValueError) as exc:
        raise ReferenceError(f"{stage}: cannot load notebook: {exc}") from None
    stamp = notebook.metadata.get("nbtest", {})
    if (
        stamp.get("status") != "ok"
        or stamp.get("mode") != record.get("mode")
        or stamp.get("environment_id") != record.get("environment_id")
        or not isinstance(stamp.get("original"), dict)
        or stamp["original"].get("sha256") != record.get("original_sha256")
    ):
        raise ReferenceError(f"{relative}: staged execution or provenance is incomplete")
    return notebook, record


def _image(payload: str) -> Tuple[Image.Image, Tuple[int, int]]:
    try:
        raw = base64.b64decode(payload, validate=True)
        with Image.open(io.BytesIO(raw)) as opened:
            if opened.format != "PNG":
                raise ValueError("image/png payload is not PNG")
            opened.load()
            size = opened.size
            image = opened.convert("RGB")
        image.thumbnail((400, 400), Image.Resampling.LANCZOS)
        return image, size
    except (TypeError, ValueError, OSError, base64.binascii.Error) as exc:
        raise ReferenceError(f"image/png cannot be decoded: {exc}") from None


def _other_mime_data(mime: str, value: Any) -> Any:
    """Preserve every non-PNG MIME value; verify binary images before hashing them."""
    if mime.startswith("image/") and mime != "image/svg+xml":
        try:
            raw = base64.b64decode(value, validate=True)
            with Image.open(io.BytesIO(raw)) as opened:
                opened.load()
                size = list(opened.size)
        except (TypeError, ValueError, OSError, base64.binascii.Error) as exc:
            raise ReferenceError(f"{mime} cannot be decoded: {exc}") from None
        return {"sha256": hashlib.sha256(raw).hexdigest(), "size": size}
    try:
        return json.loads(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ReferenceError(f"{mime} output cannot be saved as JSON: {exc}") from None


def extract(notebook: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Image.Image]]:
    """Keep output order, text and decodable figures for comparison."""
    cells: List[Dict[str, Any]] = []
    images: Dict[str, Image.Image] = {}
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code" or "nbtest-skip" in cell.metadata.get("tags", []):
            continue
        source = cell.source if isinstance(cell.source, str) else "".join(cell.source)
        item: Dict[str, Any] = {
            "position": index,
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "outputs": [],
        }
        for output_index, output in enumerate(cell.get("outputs", [])):
            kind = output.get("output_type")
            part: Dict[str, Any] = {"type": kind}
            if kind == "stream":
                part["name"] = output.get("name")
                part["text"] = str(output.get("text", ""))
            elif kind in ("display_data", "execute_result"):
                data = output.get("data", {})
                part["text"] = str(data.get("text/plain", ""))
                part["text_present"] = "text/plain" in data
                part["rich_data"] = {
                    mime: _other_mime_data(mime, value)
                    for mime, value in data.items()
                    if mime not in ("text/plain", "image/png")
                }
                part["metadata"] = dict(output.get("metadata", {}))
                if "image/png" in data:
                    image, size = _image(data["image/png"])
                    name = f"fig_{index}_{output_index}.png"
                    part["image"] = name
                    part["size"] = list(size)
                    images[name] = image
            elif kind == "error":
                part["ename"] = output.get("ename")
                part["evalue"] = output.get("evalue")
                part["traceback"] = list(output.get("traceback", []))
            else:
                raise ReferenceError(f"cell {index} output {output_index}: unsupported output type {kind!r}")
            item["outputs"].append(part)
        cells.append(item)
    return cells, images


def _inspection(state: Dict[str, Any], relative: str, record: Dict[str, Any]) -> str:
    run = state.get("last_run") or {}
    if record.get("run_id") != run.get("id"):
        return "unknown"
    entry = next((e for e in run.get("notebooks", []) if e.get("path") == relative), None)
    if not entry or entry.get("status") != "ok":
        return "unknown"
    if relative in run.get("side_effects_unavailable", []):
        return "unavailable"
    return "available"


def bless(root: Path, original: Path, state: Dict[str, Any]) -> Tuple[Path, str]:
    notebook, record = _staged(root, original, state)
    relative = original.relative_to(root).as_posix()
    environment = _json(root / "tools/nbtest/state/environment.json")
    env_id = record["environment_id"]
    if environment.get("environment_id") != env_id:
        raise ReferenceError(f"{relative}: matching complete environment document is unavailable; rerun")
    cells, images = extract(notebook)
    folder = reference_dir(root, original)
    folder.mkdir(parents=True, exist_ok=True)
    env_folder = root / REFERENCE_ROOT / "environments"
    env_folder.mkdir(parents=True, exist_ok=True)
    inspection = _inspection(state, relative, record)
    run = state.get("last_run") or {}
    side_effects = run.get("side_effects", {}).get(relative, []) if inspection == "available" else []
    source_git = environment.get("cofi", {}).get("source_git") or {}
    provenance_warnings = []
    if source_git.get("dirty") is True:
        provenance_warnings.append(
            "cofi was installed from a Git checkout with uncommitted or untracked files; "
            "review the source state before accepting this reference."
        )
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "notebook": relative,
        "source_sha256": record["original_sha256"],
        "environment_id": env_id,
        "mode": record["mode"],
        "blessed_at": utc_now(),
        "side_effect_inspection": inspection,
        "side_effects": side_effects,
        "warning": WARNING if inspection != "available" else None,
        "provenance_warnings": provenance_warnings,
    }
    payloads = {
        "cells.json": (json.dumps({"schema_version": SCHEMA_VERSION, "cells": cells}, indent=2) + "\n").encode("utf-8"),
        "environment.json": (json.dumps(environment, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    }
    for name, image in images.items():
        output = io.BytesIO()
        image.save(output, format="PNG")
        payloads[name] = output.getvalue()
    snapshot_id = _snapshot_digest(payloads)
    snapshots = folder / "snapshots"
    snapshots.mkdir(exist_ok=True)
    snapshot = snapshots / snapshot_id
    if snapshot.exists():
        if _snapshot_digest(_snapshot_files(snapshot)) != snapshot_id:
            raise ReferenceError(f"{snapshot}: existing snapshot has changed")
    else:
        scratch_dir = root / "tools/nbtest/state"
        scratch_dir.mkdir(parents=True, exist_ok=True)
        scratch = Path(tempfile.mkdtemp(prefix="reference-", dir=scratch_dir))
        try:
            for name, content in payloads.items():
                (scratch / name).write_bytes(content)
            os.replace(scratch, snapshot)
        finally:
            if scratch.exists():
                shutil.rmtree(scratch)
    canonical_environment = env_folder / f"{env_id}.json"
    if canonical_environment.exists():
        existing = _json(canonical_environment)
        try:
            same_fingerprint = fingerprint_components(existing) == fingerprint_components(environment)
        except (KeyError, TypeError, ValueError) as exc:
            raise ReferenceError(f"{canonical_environment}: invalid environment document: {exc}") from None
        if existing.get("environment_id") != env_id or not same_fingerprint:
            raise ReferenceError(f"{canonical_environment}: environment ID or fingerprint conflicts")
    else:
        atomic_write_text(canonical_environment, payloads["environment.json"].decode("utf-8"))
    metadata["snapshot"] = snapshot_id
    # This is the only pointer to the active snapshot. Replace it after every payload exists.
    atomic_write_text(folder / "reference.json", json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return folder, inspection


def _text_differences(reference: str, current: str, rtol: float, atol: float) -> List[str]:
    def parts(value: str) -> List[Tuple[str, str]]:
        found: List[Tuple[str, str]] = []
        start = 0
        for match in NUMBER.finditer(value):
            if match.start() > start:
                found.append(("text", value[start:match.start()]))
            found.append(("number", match.group()))
            start = match.end()
        if start < len(value):
            found.append(("text", value[start:]))
        return found

    old, new = parts(reference), parts(current)
    # Align surrounding text before comparing values, so inserted numbers cannot shift later matches.
    old_key = [value if kind == "text" else "<number>" for kind, value in old]
    new_key = [value if kind == "text" else "<number>" for kind, value in new]
    differences: List[str] = []
    for tag, i, j, k, l in SequenceMatcher(None, old_key, new_key, autojunk=False).get_opcodes():
        if tag == "equal":
            for left, right in zip(old[i:j], new[k:l]):
                if left[0] == "number" and right[0] == "number":
                    a, b = float(right[1]), float(left[1])
                    if not _numeric_close(a, b, rtol, atol):
                        differences.append(f"number {right[1]} differs from {left[1]}")
        else:
            differences.append("nonnumeric text or numeric layout changed")
    return differences


def compare(
    root: Path, original: Path, state: Dict[str, Any], config: ToleranceConfig, strict: bool = False
) -> Tuple[List[str], bool | None, List[str], bool, NumericTolerance | None]:
    notebook, record = _staged(root, original, state)
    folder = reference_dir(root, original)
    if not (folder / "reference.json").is_file():
        return ["no reference; run bless to create one"], None, [], True, None
    metadata = _json(folder / "reference.json")
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ReferenceError(
            f"{folder}: unsupported reference schema; rerun and bless this notebook "
            "with the current nbtest version"
        )
    snapshot = _active_snapshot(folder, metadata)
    saved = _json(snapshot / "cells.json")
    saved_environment = _json(snapshot / "environment.json")
    if (
        saved.get("schema_version") != SCHEMA_VERSION
        or saved_environment.get("environment_id") != metadata.get("environment_id")
    ):
        raise ReferenceError(f"{snapshot}: reference provenance is inconsistent")
    current, images = extract(notebook)
    previous = saved.get("cells")
    if not isinstance(previous, list):
        raise ReferenceError(f"{folder}: invalid cells.json")
    same_environment = record["environment_id"] == metadata.get("environment_id")
    kind = "same_environment" if same_environment or strict else "different_environment"
    numeric = config.resolve(original.relative_to(root).as_posix(), kind)
    rtol, atol = numeric.rtol, numeric.atol
    image_limit = 0.5 if kind == "same_environment" else 10.0
    differences: List[str] = []
    source_changes: List[str] = []
    structural = False
    if len(previous) != len(current):
        differences.append(f"code cell count {len(current)} differs from {len(previous)}")
        structural = True
    for old, new in zip(previous, current):
        label = f"cell {new['position']}"
        if old.get("position") != new["position"]:
            differences.append(f"{label}: cell position changed")
            structural = True
        if old.get("source_sha256") != new["source_sha256"]:
            source_changes.append(f"{label}: code source changed")
        before, after = old.get("outputs", []), new["outputs"]
        if len(before) != len(after):
            differences.append(f"{label}: output count {len(after)} differs from {len(before)}")
            structural = True
        for index, (left, right) in enumerate(zip(before, after)):
            prefix = f"{label} output {index}"
            if left.get("type") != right.get("type") or bool(left.get("image")) != bool(right.get("image")):
                differences.append(f"{prefix}: output type changed")
                structural = True
                continue
            for field in ("name", "ename", "evalue", "traceback", "metadata", "text_present"):
                if left.get(field) != right.get(field):
                    differences.append(f"{prefix}: {field} changed")
                    structural = True
            old_mime = left.get("rich_data", {})
            new_mime = right.get("rich_data", {})
            if set(old_mime) != set(new_mime):
                differences.append(f"{prefix}: MIME types changed: {sorted(old_mime)} -> {sorted(new_mime)}")
                structural = True
            for mime in sorted(set(old_mime) & set(new_mime)):
                if old_mime[mime] != new_mime[mime]:
                    differences.append(f"{prefix}: {mime} content changed")
            differences.extend(f"{prefix}: {item}" for item in _text_differences(
                str(left.get("text", "")), str(right.get("text", "")), rtol, atol
            ))
            if left.get("size") != right.get("size"):
                differences.append(f"{prefix}: image dimensions changed")
                structural = True
            name = left.get("image")
            if name:
                try:
                    with Image.open(snapshot / name) as opened:
                        opened.load()
                        reference_image = opened.convert("RGB")
                    candidate = images[right["image"]]
                    if candidate.size != reference_image.size:
                        differences.append(f"{prefix}: comparison image size changed")
                        structural = True
                    else:
                        rms = math.sqrt(sum(value * value for value in ImageStat.Stat(
                            ImageChops.difference(reference_image, candidate)
                        ).rms) / 3)
                        if rms > image_limit:
                            differences.append(f"{prefix}: image RMS {rms:.2f} exceeds {image_limit}")
                except (OSError, KeyError, ValueError) as exc:
                    differences.append(f"{prefix}: reference image cannot be loaded: {exc}")
                    structural = True
    return differences, same_environment, source_changes, structural, numeric
