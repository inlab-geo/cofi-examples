"""Render tools/nbtest/REPORT.md from state.json."""

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from cofi_nbtest.fileio import atomic_write_text

REPORT_RELATIVE = Path("tools") / "nbtest" / "REPORT.md"


def format_exceedance(severity: Dict[str, Dict[str, Any]]) -> str:
    """Summarise measured limit exceedances without conflating text or structure changes."""
    parts = []
    for kind, label in (("number", "numbers"), ("image", "images")):
        item = severity.get(kind, {})
        count = item.get("count", 0)
        if not count:
            continue
        worst = item.get("worst_factor")
        detail = f"worst {worst:.3g}x limit" if worst is not None else "distance unavailable"
        missing = item.get("unquantified", 0)
        if missing and worst is not None:
            detail += f"; {missing} without a finite factor"
        parts.append(f"{count} {label} ({detail})")
    return "; ".join(parts)


def _escape(value: Any) -> str:
    return " ".join(str(value or "").split()).replace("|", "\\|")


def _duration(value: Any) -> str:
    if value is None:
        return ""
    seconds = float(value)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remainder = divmod(int(round(seconds)), 60)
    return f"{minutes}m {remainder:02d}s"


def _detail(state: Dict[str, Any], run_id: str, path: str, status: str) -> str:
    record = state["notebooks"].get(path)
    if not isinstance(record, dict) or record.get("run_id") != run_id:
        return ""
    if status == "skipped":
        return f"missing optional package: `{_escape(record.get('missing'))}`"
    error = record.get("error")
    if isinstance(error, dict):
        where = f"cell {error.get('cell')}: " if error.get("cell") else ""
        return f"{where}{_escape(error.get('ename'))}: {_escape(error.get('evalue'))}"
    if not record.get("staged_written", True):
        return "no staged copy written"
    return ""


def render_report(root: Path, state: Dict[str, Any]) -> str:
    run = state.get("last_run")
    if not isinstance(run, dict):
        return "# nbtest report\n\nNo run has been recorded.\n"

    entries: List[Dict[str, Any]] = run.get("notebooks", [])
    counts = Counter(entry.get("status", "not_run") for entry in entries)
    summary_order = ("ok", "failed", "timeout", "skipped", "interrupted", "not_run")
    summary = ", ".join(f"{counts[name]} {name}" for name in summary_order if counts[name])
    lines = [
        "# nbtest report",
        "",
        f"- Run: `{_escape(run.get('id'))}`",
        f"- Mode: `{_escape(run.get('mode'))}`",
        f"- Environment: `{_escape(run.get('environment_id')) or '—'}`",
        f"- State: `{_escape(run.get('status'))}`",
        f"- Started: {_escape(run.get('started'))}",
        f"- Finished: {_escape(run.get('finished')) or '—'}",
        f"- Timeout: {run.get('timeout_s')} s per notebook",
        f"- Execution exit code: {run.get('exit_code') if run.get('exit_code') is not None else '—'}",
        f"- Targets: {', '.join(f'`{_escape(target)}`' for target in run.get('targets', []))}",
        f"- Execution summary: {summary or 'no notebooks'}",
        "",
        "## Notebooks",
        "",
        "| Notebook | Role | Status | Duration | Details |",
        "| --- | --- | --- | ---: | --- |",
    ]
    run_id = run.get("id")
    for entry in entries:
        path = entry.get("path", "")
        status = entry.get("status", "not_run")
        record = state["notebooks"].get(path)
        record = record if isinstance(record, dict) and record.get("run_id") == run_id else {}
        staged = record.get("staged_path")
        link_target = f"../../{staged or path}"
        duration = _duration(record.get("duration_s"))
        detail = _detail(state, run_id, path, status)
        lines.append(
            f"| [{_escape(path)}]({link_target}) | {_escape(entry.get('role'))} | "
            f"**{_escape(status)}** | {duration} | {detail} |"
        )

    side_effects = run.get("side_effects", {})
    unavailable = set(run.get("side_effects_unavailable", []))
    if side_effects or unavailable:
        lines.extend(["", "## Files changed by notebooks", ""])
        for notebook in [entry.get("path") for entry in entries]:
            effects = side_effects.get(notebook, [])
            if not effects and notebook not in unavailable:
                continue
            lines.append(f"### `{_escape(notebook)}`")
            lines.append("")
            if notebook in unavailable:
                lines.append("- Side-effect information unavailable (Git metadata could not be read).")
            for effect in effects:
                tracked = " — **tracked file warning**" if effect.get("tracked") else ""
                lines.append(
                    f"- {effect.get('kind')}: `{_escape(effect.get('path'))}`{tracked}"
                )
            lines.append("")
    warnings = run.get("bless_warnings", [])
    if warnings:
        lines.extend(["", "## Blessing warnings", ""])
        for warning in warnings:
            lines.append(f"- **REVIEW:** {_escape(warning)}")
    validation = run.get("validation", {})
    if validation:
        counts = Counter(result.get("status") for result in validation.values())
        validation_summary = ", ".join(
            f"{counts[name]} {name}" for name in ("pass", "changed", "no-ref")
        )
        validation_exit = run.get("validation_exit_code")
        lines.extend([
            "", "## Validation", "",
            f"- Validation targets: {', '.join(f'`{_escape(target)}`' for target in run.get('validation_targets', validation))}",
            f"- Validation summary: {validation_summary}",
            f"- Validation exit code: {validation_exit if validation_exit is not None else '—'}",
            f"- Validation finished: {_escape(run.get('validation_finished')) or '—'}",
            f"- Validation duration: {_duration(run.get('validation_duration_s')) or '—'}",
            "",
        ])
        for path, result in validation.items():
            match = result.get("environment_match")
            context = "no reference" if match is None else (
                "same environment" if match else "different environment"
            )
            qualifiers = [context]
            if result.get("structural") and result.get("status") == "changed":
                qualifiers.append("structure changed")
            if result.get("advisory"):
                qualifiers.append("advisory")
            note = f" ({'; '.join(qualifiers)})"
            lines.append(f"- `{_escape(path)}`: **{_escape(result.get('status'))}**{note}")
            numeric = result.get("numeric_tolerance")
            if numeric:
                lines.append(
                    f"  - Numeric tolerance: `rtol={numeric['rtol']:g}`, `atol={numeric['atol']:g}` "
                    f"({_escape(numeric['kind'])}; {_escape(numeric['source'])}; "
                    f"config `{_escape(numeric['config_sha256'][:12])}`)"
                )
                if numeric.get("reason"):
                    lines.append(f"  - Override reason: {_escape(numeric['reason'])}")
            severity = format_exceedance(result.get("severity", {}))
            if severity:
                lines.append(f"  - Outside tolerance: {_escape(severity)}")
            if result.get("image_review_path"):
                folder = result["image_review_path"]
                lines.append(
                    f"  - Figure review: [{_escape(result.get('image_review_count'))} pairs]"
                    f"(../../{folder}/index.md)"
                )
            for difference in result.get("differences", []):
                lines.append(f"  - {_escape(difference)}")
            for change in result.get("source_changes", []):
                lines.append(f"  - {_escape(change)} (outputs compared)")
    return "\n".join(lines).rstrip() + "\n"


def write_report(root: Path, state: Dict[str, Any]) -> Path:
    path = Path(root) / REPORT_RELATIVE
    atomic_write_text(path, render_report(root, state))
    return path

