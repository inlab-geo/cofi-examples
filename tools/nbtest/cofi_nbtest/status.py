"""Read-only, whole-repository overview of nbtest's latest saved results."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from cofi_nbtest.discover import discover_all, staged_path
from cofi_nbtest.state import load_state, sha256_file


REFERENCE_ROOT = Path("tools/nbtest/references")
REFERENCE_SCHEMA = 2
SNAPSHOT_ID = re.compile(r"[0-9a-f]{64}\Z")


def _duration(seconds):
    if seconds is None:
        return "unknown duration"
    minutes, remaining = divmod(int(round(seconds)), 60)
    return f"{minutes}m {remaining:02d}s" if minutes else f"{seconds:.1f}s"


def _run_duration(run):
    try:
        start = datetime.fromisoformat(run["started"])
        finish = datetime.fromisoformat(run["finished"])
        return _duration((finish - start).total_seconds())
    except (KeyError, TypeError, ValueError):
        return "unknown duration"


def _reference(root, notebook):
    """Check the active pointer cheaply; validate performs full snapshot verification."""
    pointer = root / REFERENCE_ROOT / notebook.relative_to(root).with_suffix("") / "reference.json"
    if not pointer.is_file():
        return "missing", [], None
    try:
        raw = pointer.read_bytes()
        metadata = json.loads(raw.decode("utf-8"))
        snapshot_id = metadata.get("snapshot")
        if (
            metadata.get("schema_version") != REFERENCE_SCHEMA
            or not isinstance(snapshot_id, str)
            or not SNAPSHOT_ID.fullmatch(snapshot_id)
            or not (pointer.parent / "snapshots" / snapshot_id).is_dir()
        ):
            return "invalid", [], None
        warnings = list(metadata.get("provenance_warnings") or [])
        if metadata.get("side_effect_inspection") in ("unavailable", "unknown"):
            warnings.append("reference side-effect inspection was not confirmed")
        source_hash = metadata.get("source_sha256")
        if not isinstance(source_hash, str) or sha256_file(notebook) != source_hash:
            return "stale", warnings, hashlib.sha256(raw).hexdigest()
        return "active", warnings, hashlib.sha256(raw).hexdigest()
    except (OSError, UnicodeError, ValueError, AttributeError, TypeError):
        return "invalid", [], None


def _saved_result_issue(root, notebook, record, *, latest_run_id=None):
    """Check that a saved output still matches the source and staged file on disk."""
    if not isinstance(record, dict) or not record.get("staged_written"):
        return "saved result missing"
    if latest_run_id is not None and record.get("run_id") != latest_run_id:
        return "latest run record missing"
    stage = staged_path(notebook)
    if record.get("staged_path") != stage.relative_to(root).as_posix():
        return "saved staged path changed"
    try:
        if sha256_file(notebook) != record.get("original_sha256"):
            return "source edited since execution"
        if sha256_file(stage) != record.get("staged_sha256"):
            return "staged output changed since execution"
    except OSError:
        return "saved result file missing or unreadable"
    return None


def render_status(root):
    """Derive counts from discovery, reference pointers and one latest-run record."""
    root = Path(root).resolve()
    notebooks = discover_all(root)
    paths = [notebook.relative_to(root).as_posix() for notebook in notebooks]
    known = set(paths)
    state = load_state(root)
    run = state.get("last_run")

    reference_counts = Counter()
    reference_hashes = {}
    warnings = set()
    attention = defaultdict(set)
    for notebook, path in zip(notebooks, paths):
        condition, reference_warnings, reference_hash = _reference(root, notebook)
        reference_counts[condition] += 1
        reference_hashes[path] = reference_hash
        if reference_warnings:
            warnings.add(path)
            attention[path].add("reference provenance warning")
        if condition in ("invalid", "stale"):
            attention[path].add("reference " + condition)

    lines = [f"nbtest status — {len(notebooks)} notebooks discovered"]
    if run is None:
        lines.append("Latest execution: none (run a notebook to establish a result)")
        lines.append("Latest comparison: none")
        execution_paths = set()
        compared_paths = set()
    else:
        entries = run.get("notebooks") or []
        execution_paths = {entry.get("path") for entry in entries if entry.get("path") in known}
        execution = Counter(entry.get("status", "not_run") for entry in entries)
        scope = "full suite" if execution_paths == known else "targeted"
        lines.append(
            f"Latest execution: {scope} {len(execution_paths)}/{len(notebooks)} "
            f"({len(known - execution_paths)} not selected)"
        )
        lines.append(
            f"  {run.get('status', 'unknown')} · {run.get('finished') or run.get('started') or 'date unknown'} "
            f"· {run.get('mode', 'mode unknown')} · {run.get('environment_id', 'environment unknown')} "
            f"· {_run_duration(run)} · exit {run.get('exit_code', 'pending')}"
        )
        lines.append(
            f"  completed without cell errors {execution['ok']} · failed {execution['failed']} "
            f"· timeout {execution['timeout']} · skipped {execution['skipped']} "
            f"· interrupted {execution['interrupted']} · pending {execution['not_run']}"
        )
        for entry in entries:
            path, outcome = entry.get("path"), entry.get("status")
            if path in known and outcome in ("failed", "timeout", "skipped", "interrupted"):
                attention[path].add("execution " + outcome)

        validation = run.get("validation") or {}
        compared_paths = set(run.get("validation_targets") or validation.keys()) & known
        if compared_paths:
            comparison = Counter(
                validation.get(path, {}).get("status", "unchecked") for path in compared_paths
            )
            lines.append(
                f"Latest comparison: {len(compared_paths)}/{len(notebooks)} "
                f"({len(known - compared_paths)} not compared) · exit "
                f"{run.get('validation_exit_code', 'unknown')}"
            )
            lines.append(
                f"  {run.get('validation_finished') or 'date unrecorded'} · "
                f"{_duration(run.get('validation_duration_s'))}"
            )
            lines.append(
                f"  match {comparison['pass']} · changed {comparison['changed']} "
                f"· no reference {comparison['no-ref']} · unchecked {comparison['unchecked']}"
            )
            for path in compared_paths:
                outcome = validation.get(path, {}).get("status", "unchecked")
                if outcome != "pass":
                    attention[path].add("comparison " + outcome)
        else:
            lines.append("Latest comparison: none")

        records = state["notebooks"]
        completed_paths = {
            entry.get("path") for entry in entries
            if entry.get("status") == "ok" and entry.get("path") in known
        }
        current_outputs = 0
        stale_outputs = 0
        for path in sorted(completed_paths | compared_paths):
            latest_run_id = run.get("id") if path in completed_paths else None
            issue = _saved_result_issue(root, root / path, records.get(path), latest_run_id=latest_run_id)
            if issue:
                stale_outputs += 1
                attention[path].add(issue)
            else:
                current_outputs += 1
        lines.append(f"Saved outputs: {current_outputs} current · {stale_outputs} stale or missing")

        if compared_paths:
            tolerance_path = root / "tools/nbtest/tolerances.json"
            try:
                current_tolerances = sha256_file(tolerance_path)
            except OSError:
                current_tolerances = None
            outdated = 0
            for path in compared_paths:
                result = validation.get(path) or {}
                saved_reference = result.get("reference_sha256", "unrecorded")
                saved_tolerances = (result.get("numeric_tolerance") or {}).get("config_sha256")
                reasons = []
                if saved_reference == "unrecorded":
                    reasons.append("reference identity not recorded; validate again")
                elif saved_reference != reference_hashes[path]:
                    reasons.append("reference changed since comparison")
                if saved_tolerances is not None and saved_tolerances != current_tolerances:
                    reasons.append("tolerance policy changed since comparison")
                if reasons:
                    outdated += 1
                    attention[path].update(reasons)
            lines.append(f"Comparison currency: {len(compared_paths) - outdated} current · {outdated} needs recheck")

        side_effects = run.get("side_effects") or {}
        for path, effects in side_effects.items():
            if path in known and any(effect.get("tracked") for effect in effects):
                warnings.add(path)
                attention[path].add("tracked file changed")
        for path in run.get("side_effects_unavailable") or []:
            if path in known:
                warnings.add(path)
                attention[path].add("side-effect inspection unavailable")
        for warning in run.get("bless_warnings") or []:
            path = warning.split(":", 1)[0]
            if path in known:
                warnings.add(path)
                attention[path].add("blessing warning")

    lines.append(
        f"Reference coverage (this checkout): {reference_counts['active']} blessed (active pointers) "
        f"· {reference_counts['missing']} missing "
        f"· {reference_counts['stale']} stale source · {reference_counts['invalid']} invalid"
    )
    lines.append(
        f"Known review warnings: {len(warnings)} notebook(s) "
        "(notebook stderr warnings are not classified)"
    )
    lines.append(f"Needs review: {len(attention)} notebook(s) with known issues")
    for path in sorted(attention):
        lines.append(f"  {path}: {', '.join(sorted(attention[path]))}")

    if run is not None and run.get("status") == "complete" and execution_paths == known and compared_paths == known:
        passed = (
            all(entry.get("status") == "ok" for entry in run.get("notebooks") or [])
            and all((run.get("validation") or {}).get(path, {}).get("status") == "pass" for path in known)
            and not attention
        )
        lines.append("Whole-suite verdict: " + ("PASS" if passed else "NEEDS REVIEW"))
    else:
        lines.append("Whole-suite verdict: unavailable (latest execution and comparison did not both cover all notebooks)")
    lines.append("Reference snapshot integrity is checked by validate, not status.")
    return "\n".join(lines)
