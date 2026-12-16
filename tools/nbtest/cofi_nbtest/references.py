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
from typing import Any, Dict, List, Optional, Tuple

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
OBJECT_ADDRESS = re.compile(r"(?<= at )0x[0-9a-fA-F]+(?=>)")
XARRAY_SECTION = re.compile(r"(?<=section-)[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
WIDGET_MODEL_ID = re.compile(r"[0-9a-f]{32}")
SITE_PACKAGES = re.compile(r"(?:/[\w.+-]+)+/site-packages/")
IPYKERNEL_SOURCE = re.compile(r"^/[^\s:]+/ipykernel_\d+/", re.MULTILINE)
FIGURE_REPR = re.compile(r"<Figure size \d+x\d+ with \d+ Axes?>")
PROGRESS = re.compile(
    r"^\s*(?P<label>.*?)\s*(?P<percent>\d{1,3})%\|[^|]*\|\s*"
    r"(?P<count>\d+)/(?P<total>\d+)\s*\[[^\]]*\]\s*$"
)
PYGIMLI_TIMESTAMP = re.compile(r"(?m)^\d{2}/\d{2}/\d{2} - \d{2}:\d{2}:\d{2}(?= - pyGIMLi - )")
PYGIMLI_CACHE_DETAILS = re.compile(r"(Cache [^\n]+? (?:restored|stored)) \([^\n)]*\): /[^\s\n]+")
TIMING_NUMBER = r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
FOP_TIMING = re.compile(r"(?m)^(FOP updating mesh dependencies \.\.\. )" + TIMING_NUMBER + r"(?= s$)")
POTENTIAL_TIMING = re.compile(r"(?m)^(Allocating memory for primary potential\.+ )" + TIMING_NUMBER + r"$")
FORWARD_TIMING = re.compile(r"(?m)^(Forward: time: )" + TIMING_NUMBER + r"(?=s$)")
NON_NEUMANN_TIMING = re.compile(r"(?m)(?<=Found non-Neumann domain\n)" + TIMING_NUMBER + r"(?= s$)")
RELATIVE_ERROR_WARNING = (
    "relativeError set to a value > 0.5 .. assuming this is a percentage Error level "
    "dividing them by 100\n"
)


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
        or (record.get("mode") == "image" and stamp.get("image_sha256") != record.get("image_sha256"))
        or not isinstance(stamp.get("original"), dict)
        or stamp["original"].get("sha256") != record.get("original_sha256")
    ):
        raise ReferenceError(f"{relative}: staged execution or provenance is incomplete")
    if any(
        output.get("output_type") == "error"
        for cell in notebook.cells if cell.cell_type == "code"
        for output in cell.get("outputs", [])
    ):
        raise ReferenceError(f"{relative}: staged execution contains a cell error")
    return notebook, record


def _image(payload: str) -> Tuple[Image.Image, Tuple[int, int]]:
    try:
        raw = base64.b64decode(payload, validate=True)
        with Image.open(io.BytesIO(raw)) as opened:
            if opened.format != "PNG":
                raise ValueError("image/png payload is not PNG")
            opened.load()
            size = opened.size
            # Preserve the existing RGB resize path for older references while also
            # retaining alpha; RGBA resizing can round RGB pixels differently.
            image = opened.convert("RGB")
            alpha = opened.convert("RGBA").getchannel("A")
        image.thumbnail((400, 400), Image.Resampling.LANCZOS)
        alpha.thumbnail((400, 400), Image.Resampling.LANCZOS)
        if alpha.size != image.size:
            alpha = alpha.resize(image.size, Image.Resampling.LANCZOS)
        image = Image.merge("RGBA", (*image.split(), alpha))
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
        if cell.cell_type != "code":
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
    if record.get("mode") == "image":
        saved_hash = record.get("image_sha256")
        current_hash = os.environ.get("NBTEST_IMAGE_SHA256")
        document_hash = (environment.get("container") or {}).get("sif_sha256")
        if not (
            isinstance(saved_hash, str)
            and re.fullmatch(r"[0-9a-f]{64}", saved_hash)
            and saved_hash == current_hash == document_hash
        ):
            raise ReferenceError(f"{relative}: image bytes differ from the staged run; rerun before blessing")
    cells, images = extract(notebook)
    folder = reference_dir(root, original)
    folder.mkdir(parents=True, exist_ok=True)
    env_folder = root / REFERENCE_ROOT / "environments"
    env_folder.mkdir(parents=True, exist_ok=True)
    inspection = _inspection(state, relative, record)
    run = state.get("last_run") or {}
    side_effects = run.get("side_effects", {}).get(relative, []) if inspection == "available" else []
    source_git = environment.get("cofi", {}).get("source_git") or {}
    editable = bool((environment.get("cofi", {}).get("installation") or {}).get("editable"))
    provenance_warnings = []
    if source_git.get("dirty") is True:
        digest = source_git.get("dirty_digest")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ReferenceError(f"{relative}: dirty cofi source lacks a content digest; rerun before blessing")
        provenance_warnings.append(
            "development reference: imported cofi source has uncommitted or untracked files "
            f"(digest {digest[:12]}); review those changes before accepting this reference."
        )
    elif editable and (source_git.get("dirty") is None or not source_git.get("scope")):
        provenance_warnings.append(
            "editable cofi source could not be fully inspected; review the package source before accepting this reference."
        )
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "notebook": relative,
        "source_sha256": record["original_sha256"],
        "inputs_sha256": record.get("inputs_sha256"),
        "input_file_count": record.get("input_file_count"),
        "environment_id": env_id,
        "mode": record["mode"],
        "blessed_at": utc_now(),
        "side_effect_inspection": inspection,
        "side_effects": side_effects,
        "warning": WARNING if inspection != "available" else None,
        "provenance_warnings": provenance_warnings,
        "source_state": "development" if source_git.get("dirty") is True else (
            "unverified" if editable and source_git.get("dirty") is None else "recorded"
        ),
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


def _text_differences(
    reference: str, current: str, rtol: float, atol: float,
    exceedances: Optional[List[Tuple[str, Optional[float]]]] = None,
) -> List[str]:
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
                        delta = abs(a - b)
                        allowed = atol + rtol * abs(b)
                        factor = delta / allowed if 0 < allowed < math.inf and math.isfinite(delta) else None
                        if factor is not None and not math.isfinite(factor):
                            factor = None
                        if exceedances is not None:
                            exceedances.append(("number", factor))
                        if factor is not None:
                            distance = f"abs diff {delta:.3g} > allowed {allowed:.3g} ({factor:.3g}x limit)"
                        elif allowed == 0 and math.isfinite(delta):
                            distance = f"abs diff {delta:.3g}; zero deviation allowed"
                        else:
                            distance = "tolerance distance unavailable for non-finite value"
                        differences.append(
                            f"number {right[1]} vs reference {left[1]}: {distance}"
                        )
        else:
            differences.append("nonnumeric text or numeric layout changed")
    return differences


def _comparison_text(value: str, mime: str = "") -> str:
    """Mask only measured presentation identifiers, leaving numerical results intact."""
    value = OBJECT_ADDRESS.sub("0x<address>", value)
    value = SITE_PACKAGES.sub("<site-packages>/", value)
    value = IPYKERNEL_SOURCE.sub("<ipykernel>/", value)
    value = PYGIMLI_TIMESTAMP.sub("<pygimli-time>", value)
    value = PYGIMLI_CACHE_DETAILS.sub(r"\1 (<cache details>)", value)
    value = FOP_TIMING.sub(r"\1<elapsed>", value)
    value = POTENTIAL_TIMING.sub(r"\1<elapsed>", value)
    value = FORWARD_TIMING.sub(r"\1<elapsed>", value)
    value = NON_NEUMANN_TIMING.sub("<elapsed>", value)
    if RELATIVE_ERROR_WARNING in value:
        count = value.count(RELATIVE_ERROR_WARNING)
        value = RELATIVE_ERROR_WARNING * count + value.replace(RELATIVE_ERROR_WARNING, "")
    if mime == "text/html":
        value = XARRAY_SECTION.sub("<section-id>", value)
    return value


def _comparison_rich_data(mime: str, value: Any, text: str) -> Any:
    """Ignore IDs only for observed tqdm progress widgets."""
    if (
        mime != "application/vnd.jupyter.widget-view+json"
        or not isinstance(value, dict)
        or _progress_frames(text) is None
    ):
        return value
    model_id = value.get("model_id")
    if isinstance(model_id, str) and WIDGET_MODEL_ID.fullmatch(model_id):
        return {**value, "model_id": "<generated-model-id>"}
    return value


def _progress_frames(value: str) -> List[str] | None:
    """Recognise a stream made entirely of tqdm-style progress updates."""
    lines = [line for line in value.splitlines() if line.strip()]
    if not lines:
        return None
    frames = []
    for line in lines:
        match = PROGRESS.fullmatch(line)
        if match is None:
            return None
        frames.append(
            f"{match['label'].strip()} {match['percent']}% "
            f"{match['count']}/{match['total']}"
        )
    return frames


def _comparison_outputs(outputs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collapse progress and incidental stream chunk boundaries for comparison."""
    result: List[Dict[str, Any]] = []
    pending: List[str] = []
    pending_name = ""

    def flush() -> None:
        if pending:
            final = [frame for frame in pending if re.search(r" 100% \d+/\d+$", frame)]
            if pending[-1] not in final:
                final.append(pending[-1])
            result.extend(
                {"type": "stream", "name": pending_name, "text": frame, "_progress": True}
                for frame in final
            )
            pending.clear()

    for output in outputs:
        frames = _progress_frames(str(output.get("text", ""))) if output.get("type") == "stream" else None
        if frames is not None:
            if pending and output.get("name") != pending_name:
                flush()
            pending_name = str(output.get("name", ""))
            pending.extend(frames)
        else:
            flush()
            if (
                output.get("type") == "stream"
                and result
                and result[-1].get("type") == "stream"
                and result[-1].get("name") == output.get("name")
                and not result[-1].get("_progress")
            ):
                result[-1] = {
                    **result[-1],
                    "text": str(result[-1].get("text", "")) + str(output.get("text", "")),
                }
            else:
                result.append(output)
    flush()
    return result


def _pair_code_cells(
    previous: List[Dict[str, Any]], current: List[Dict[str, Any]]
) -> Tuple[List[Tuple[Dict[str, Any], Dict[str, Any], int]], List[str]]:
    """Anchor unchanged code by source, then pair edited cells within gaps."""
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any], int]] = []
    structural: List[str] = []
    before = [cell.get("source_sha256") for cell in previous]
    after = [cell.get("source_sha256") for cell in current]
    for tag, old_start, old_end, new_start, new_end in SequenceMatcher(
        None, before, after, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            for old_index, new_index in zip(range(old_start, old_end), range(new_start, new_end)):
                pairs.append((previous[old_index], current[new_index], new_index + 1))
            continue
        common = min(old_end - old_start, new_end - new_start)
        for offset in range(common):
            old_index, new_index = old_start + offset, new_start + offset
            pairs.append((previous[old_index], current[new_index], new_index + 1))
        for old_index in range(old_start + common, old_end):
            structural.append(
                f"code cell {old_index + 1} (notebook cell {previous[old_index]['position']}) removed"
            )
        for new_index in range(new_start + common, new_end):
            structural.append(
                f"code cell {new_index + 1} (notebook cell {current[new_index]['position']}) added"
            )
    return pairs, structural


def _material_image_size_change(before: Any, after: Any) -> bool:
    """Treat a one-pixel render bounding-box change as presentation drift."""
    if before == after:
        return False
    if not (
        isinstance(before, list)
        and isinstance(after, list)
        and len(before) == len(after) == 2
        and all(isinstance(value, int) for value in before + after)
    ):
        return True
    return any(abs(old - new) > 1 for old, new in zip(before, after))


def _small_thumbnail_drift(
    before: Any, after: Any, old_thumb: Tuple[int, int], new_thumb: Tuple[int, int]
) -> bool:
    """Allow thumbnail rounding from a one-pixel original render drift."""
    return (
        isinstance(before, list)
        and isinstance(after, list)
        and len(before) == len(after) == 2
        and all(isinstance(value, int) for value in before + after)
        and before != after
        and all(abs(old - new) <= 1 for old, new in zip(before, after))
        and all(abs(old - new) <= 2 for old, new in zip(old_thumb, new_thumb))
    )


def _environment_version_lines(
    outputs: List[Dict[str, Any]], environment: Dict[str, Any]
) -> List[str] | None:
    """Recognise stdout that contains only versions recorded in this environment."""
    if not outputs or any(item.get("type") != "stream" or item.get("name") != "stdout" for item in outputs):
        return None
    lines = "".join(str(item.get("text", "")) for item in outputs).splitlines()
    if not lines:
        return None
    packages = environment.get("packages", {})
    cofi = environment.get("cofi", {})
    if not isinstance(packages, dict) or not isinstance(cofi, dict):
        return None
    names: List[str] = []
    for line in lines:
        name, separator, version = line.partition(" ")
        if not separator or not name or not version or name in names:
            return None
        if name == "cofi":
            expected = cofi.get("version")
        else:
            package = packages.get(name)
            expected = package.get("version") if isinstance(package, dict) else None
        if not isinstance(expected, str) or version != expected:
            return None
        names.append(name)
    return names


def _input_change_note(reference: Dict[str, Any], record: Dict[str, Any]) -> str | None:
    old, new = reference.get("inputs_sha256"), record.get("inputs_sha256")
    if not (isinstance(old, str) and isinstance(new, str)) or old == new:
        return None
    return (
        "input files changed since blessing "
        f"(reference {old[:12]}, {reference.get('input_file_count')} files; "
        f"current {new[:12]}, {record.get('input_file_count')} files)"
    )


def compare(
    root: Path, original: Path, state: Dict[str, Any], config: ToleranceConfig, strict: bool = False
) -> Tuple[List[str], bool | None, List[str], bool, NumericTolerance | None, Dict[str, Dict[str, Any]]]:
    notebook, record = _staged(root, original, state)
    folder = reference_dir(root, original)
    if not (folder / "reference.json").is_file():
        return ["no reference; run bless to create one"], None, [], True, None, {}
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
    try:
        staged_environment = _json(root / "tools/nbtest/state/environment.json")
    except ReferenceError:
        staged_environment = {}
    if staged_environment.get("environment_id") != record["environment_id"]:
        staged_environment = {}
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
    exceedances: List[Tuple[str, Optional[float]]] = []
    structural = False
    if len(previous) != len(current):
        differences.append(f"code cell count {len(current)} differs from {len(previous)}")
        structural = True
    paired, code_changes = _pair_code_cells(previous, current)
    differences.extend(code_changes)
    structural = structural or bool(code_changes)
    for old, new, ordinal in paired:
        label = f"code cell {ordinal} (notebook cell {new['position']})"
        if old.get("source_sha256") != new["source_sha256"]:
            source_changes.append(f"{label}: code source changed")
        before = _comparison_outputs(old.get("outputs", []))
        after = _comparison_outputs(new["outputs"])
        version_only = False
        if (
            not same_environment
            and old.get("source_sha256") == new["source_sha256"]
            and len(before) == len(after)
        ):
            old_versions = _environment_version_lines(before, saved_environment)
            version_only = old_versions is not None and old_versions == _environment_version_lines(
                after, staged_environment
            )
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
                if mime in ("text/html", "text/markdown"):
                    differences.extend(f"{prefix} {mime}: {item}" for item in _text_differences(
                        _comparison_text(str(old_mime[mime]), mime),
                        _comparison_text(str(new_mime[mime]), mime), rtol, atol, exceedances
                    ))
                elif _comparison_rich_data(mime, old_mime[mime], str(left.get("text", ""))) != (
                    _comparison_rich_data(mime, new_mime[mime], str(right.get("text", "")))
                ):
                    differences.append(f"{prefix}: {mime} content changed")
            # PNG and Markdown already carry the meaningful rendering; their plain-text
            # object repr is a duplicate and may contain volatile presentation details.
            duplicate_text = (
                bool(left.get("image")) and FIGURE_REPR.fullmatch(str(left.get("text", "")))
                and FIGURE_REPR.fullmatch(str(right.get("text", "")))
            ) or (
                "text/markdown" in old_mime and "text/markdown" in new_mime
                and str(left.get("text", "")).startswith("<IPython.core.display.Markdown object")
                and str(right.get("text", "")).startswith("<IPython.core.display.Markdown object")
            )
            if not duplicate_text and not version_only:
                left_text, right_text = str(left.get("text", "")), str(right.get("text", ""))
                widget = "application/vnd.jupyter.widget-view+json"
                left_progress = _progress_frames(left_text) if widget in old_mime else None
                right_progress = _progress_frames(right_text) if widget in new_mime else None
                if left_progress is not None and right_progress is not None:
                    if left_progress != right_progress:
                        differences.append(f"{prefix}: progress status changed")
                else:
                    differences.extend(f"{prefix}: {item}" for item in _text_differences(
                        _comparison_text(left_text), _comparison_text(right_text), rtol, atol, exceedances
                    ))
            if _material_image_size_change(left.get("size"), right.get("size")):
                differences.append(f"{prefix}: image dimensions changed")
                structural = True
            name = left.get("image")
            if name:
                try:
                    with Image.open(snapshot / name) as opened:
                        opened.load()
                        reference_image = opened.convert("RGBA")
                    candidate = images[right["image"]]
                    align_thumbnail = candidate.size != reference_image.size and _small_thumbnail_drift(
                        left.get("size"), right.get("size"), reference_image.size, candidate.size
                    )
                    if candidate.size != reference_image.size and not align_thumbnail:
                        differences.append(f"{prefix}: comparison image size changed")
                        structural = True
                    else:
                        # Compare what a white-backed viewer shows and alpha separately. RGB values
                        # in fully transparent pixels do not affect the visible image.
                        white_before = Image.new("RGBA", reference_image.size, (255, 255, 255, 255))
                        white_after = Image.new("RGBA", candidate.size, (255, 255, 255, 255))
                        shown_before = Image.alpha_composite(white_before, reference_image).convert("RGB")
                        shown_after = Image.alpha_composite(white_after, candidate).convert("RGB")
                        alpha_after = candidate.getchannel("A")
                        if align_thumbnail:
                            shown_after = shown_after.resize(reference_image.size, Image.Resampling.LANCZOS)
                            alpha_after = alpha_after.resize(reference_image.size, Image.Resampling.LANCZOS)
                        channels = ImageStat.Stat(ImageChops.difference(shown_before, shown_after)).rms
                        rgb_rms = math.sqrt(sum(value * value for value in channels) / 3)
                        alpha_rms = ImageStat.Stat(ImageChops.difference(
                            reference_image.getchannel("A"), alpha_after
                        )).rms[0]
                        rms = max(rgb_rms, alpha_rms)
                        if rms > image_limit:
                            factor = rms / image_limit
                            exceedances.append(("image", factor))
                            differences.append(
                                f"{prefix}: image RMS {rms:.2f} > limit {image_limit:g} "
                                f"({factor:.3g}x limit; excess {rms - image_limit:.2f} on 0-255 scale)"
                            )
                except (OSError, KeyError, ValueError) as exc:
                    differences.append(f"{prefix}: reference image cannot be loaded: {exc}")
                    structural = True
    if differences:
        input_note = _input_change_note(metadata, record)
        if input_note is not None:
            differences.append(input_note)
    severity = {}
    for kind in ("number", "image"):
        ratios = [ratio for item_kind, ratio in exceedances if item_kind == kind and ratio is not None]
        count = sum(item_kind == kind for item_kind, _ in exceedances)
        if count:
            severity[kind] = {
                "count": count,
                "worst_factor": max(ratios) if ratios else None,
                "unquantified": count - len(ratios),
            }
    return differences, same_environment, source_changes, structural, numeric, severity
