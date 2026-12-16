"""Command line for local notebook execution and reporting."""

import argparse
import importlib
import importlib.metadata
import json
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[3]  # cofi_nbtest -> nbtest -> tools -> repo root
REQUIRED = ("nbclient", "nbformat", "ipykernel", "jupyter_client", "jupyter_core")
DEFAULT_TIMEOUT_S = 10800  # 3 hours per notebook (maintainer decision 2026-11-25)


def _requirement_errors() -> List[str]:
    """Import execution requirements, including their transitive dependencies."""
    errors = []
    for name in REQUIRED:
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as exc:
            missing = exc.name or name
            detail = "not installed" if missing == name else f"missing dependency {missing}"
            errors.append(f"{name}: {detail}")
        except (ImportError, OSError) as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    return errors


def _version(dist: str) -> str:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes}m {secs:02d}s"


def _one_line(text: Optional[str], limit: int = 160) -> str:
    line = " ".join((text or "").split())
    return line if len(line) <= limit else line[: limit - 1] + "…"


def _preview_differences(differences: List[str], limit: int = 6) -> List[str]:
    """Show varied reasons in the terminal; REPORT.md retains their original order."""
    def category(item: str) -> str:
        if any(marker in item for marker in (
            "output count", "output type changed", "MIME types changed", "image dimensions",
            "comparison image size", "code cell count", "code cell added", "code cell removed",
        )):
            return "structure"
        if "image RMS" in item or "image cannot be loaded" in item:
            return "image"
        if ": number " in item:
            return "number"
        if "input files changed" in item:
            return "input"
        return "other"

    picked: List[int] = []
    for kind in ("structure", "image", "number", "input", "other"):
        for index, item in enumerate(differences):
            if index not in picked and category(item) == kind:
                picked.append(index)
                break
    for index in range(len(differences)):
        if len(picked) >= limit:
            break
        if index not in picked:
            picked.append(index)
    return [differences[index] for index in picked[:limit]]


def _persist(state: Dict[str, Any]) -> None:
    from cofi_nbtest.report import write_report
    from cofi_nbtest.state import save_state

    save_state(ROOT, state)
    write_report(ROOT, state)


def _print_side_effects(effects: List[Dict[str, Any]]) -> None:
    for effect in effects:
        warning = " [TRACKED FILE WARNING]" if effect["tracked"] else ""
        print(f"      {effect['kind']} {effect['path']}{warning}")


def _cmd_run(args: argparse.Namespace) -> int:
    from cofi_nbtest.kernel import runtime_environment

    with runtime_environment(ROOT):
        return _cmd_run_in_environment(args)


def _cmd_run_in_environment(args: argparse.Namespace) -> int:
    from cofi_nbtest.discover import TargetError, resolve_targets, staged_path
    from cofi_nbtest.effects import EffectsError, compare_snapshots, input_fingerprint, snapshot_folder
    from cofi_nbtest.environment import RuntimeContextError, collect_runtime_context, write_environment
    from cofi_nbtest.kernel import private_kernel
    from cofi_nbtest.runner import Interrupted, run_notebook
    from cofi_nbtest.state import (
        StateError,
        begin_run,
        finish_run,
        load_state,
        preflight_staged,
        record_interrupted,
        record_result,
        record_side_effects,
        record_side_effects_unavailable,
    )

    try:
        notebooks, prerequisites = resolve_targets(ROOT, args.targets)
        state = load_state(ROOT)
        expected_staged, forced = preflight_staged(ROOT, state, notebooks, args.force)
        context = collect_runtime_context(ROOT)
    except (RuntimeContextError, TargetError, StateError) as exc:
        print(f"nbtest: {exc}", file=sys.stderr)
        return 2

    if forced:
        print("nbtest: --force will replace untrusted staged notebook(s):")
        for path in forced:
            print(f"  {path.relative_to(ROOT).as_posix()}")
        print()

    mode_detail = (
        f"{context.mode} ({context.image_path})" if context.mode == "image" else context.mode
    )
    print(
        f"nbtest mode: {mode_detail} "
        f"(Python {sys.version.split()[0]} at {sys.executable}, cofi {_version('cofi')}, "
        f"{context.environment_id})"
    )
    print(f"{len(notebooks)} notebook(s), timeout {args.timeout} s per notebook\n")

    write_environment(ROOT, context.environment)
    begin_run(
        state,
        args.targets,
        notebooks,
        prerequisites,
        ROOT,
        args.timeout,
        context,
    )
    width = len(str(len(notebooks)))
    counts = {"ok": 0, "failed": 0, "timeout": 0, "skipped": 0}
    t0 = time.monotonic()
    current: Optional[Path] = None
    before: Optional[Dict[str, Dict[str, Any]]] = None
    final_status: Optional[str] = None
    exit_code = 2
    previous_sigint: Any = None

    try:
        # Save the complete plan before a kernel starts, then update it after every notebook.
        _persist(state)
        with private_kernel() as kernel_name:
            for i, nb in enumerate(notebooks, start=1):
                current = nb
                rel = nb.relative_to(ROOT).as_posix()
                try:
                    before = snapshot_folder(ROOT, nb.parent, exclude=staged_path(nb))
                except (EffectsError, OSError) as exc:
                    before = None
                    record_side_effects_unavailable(state, ROOT, nb)
                    print(f"nbtest: side effects unavailable for {rel}: {exc}", file=sys.stderr)
                inputs = input_fingerprint(before) if before is not None else None
                tag = " (prerequisite)" if nb in prerequisites else ""
                print(f"[{i:>{width}}/{len(notebooks)}] {rel}{tag} ...", end="", flush=True)

                result = run_notebook(
                    nb,
                    ROOT,
                    kernel_name,
                    args.timeout,
                    expected_staged[nb],
                    context,
                )
                # Trust the staged file as soon as execution returns. If side-effect inspection is
                # interrupted afterwards, the completed result is still recorded accurately.
                record_result(
                    state,
                    ROOT,
                    result,
                    context,
                    inputs,
                )
                current = None
                counts[result.status] += 1
                effects: List[Dict[str, Any]] = []
                if before is not None:
                    try:
                        after = snapshot_folder(ROOT, nb.parent, exclude=staged_path(nb))
                    except (EffectsError, OSError) as exc:
                        record_side_effects_unavailable(state, ROOT, nb)
                        print(f"nbtest: side effects unavailable for {rel}: {exc}", file=sys.stderr)
                    else:
                        effects = compare_snapshots(before, after)
                        record_side_effects(state, ROOT, nb, effects)
                before = None
                _persist(state)

                took = _fmt_duration(result.duration_s)
                if result.status == "ok":
                    print(f" ok ({took})")
                elif result.status == "skipped":
                    print(f" skipped (missing: {result.missing}) ({took})")
                else:
                    where = f"cell {result.cell}: " if result.cell else ""
                    print(f" {result.status} ({took})\n      {where}{result.ename}: {_one_line(result.evalue)}")
                    if result.kernel_log:
                        print("      kernel output (last lines):")
                        for line in result.kernel_log.splitlines():
                            print(f"        {line}")
                _print_side_effects(effects)

        final_status = "complete"
        exit_code = 1 if counts["failed"] or counts["timeout"] else 0
    except (Interrupted, KeyboardInterrupt):
        # A notebook may have changed files before it was interrupted. Capture those changes when
        # possible, but never let side-effect reporting prevent a clean Ctrl-C exit.
        try:
            previous_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
        except (AttributeError, ValueError):
            previous_sigint = None
        record_interrupted(state, ROOT, current)
        effects: List[Dict[str, Any]] = []
        if current is not None and before is not None:
            try:
                after = snapshot_folder(ROOT, current.parent, exclude=staged_path(current))
                effects = compare_snapshots(before, after)
            except (EffectsError, OSError) as exc:
                record_side_effects_unavailable(state, ROOT, current)
                print(f"\nnbtest: could not inspect side effects after interruption: {exc}", file=sys.stderr)
            else:
                record_side_effects(state, ROOT, current, effects)
        if current is not None:
            print(" interrupted (staged copy left unchanged)")
        else:
            print("\ninterrupted while recording results")
        _print_side_effects(effects)
        final_status = "interrupted"
        exit_code = 130
    finally:
        # Unexpected exceptions propagate to the terminal, but state still records a safely
        # aborted run. Internal exception diagnostics deliberately do not enter state.json.
        if final_status is None:
            finish_run(state, "aborted", 2)
        else:
            finish_run(state, final_status, exit_code)
        try:
            _persist(state)
        finally:
            if previous_sigint is not None:
                signal.signal(signal.SIGINT, previous_sigint)

    total = sum(counts.values())
    summary = ", ".join(f"{n} {key}" for key, n in counts.items())
    print(f"\n{total} of {len(notebooks)} run: {summary} ({_fmt_duration(time.monotonic() - t0)})")
    if final_status == "interrupted":
        print("interrupted by Ctrl-C")
    return exit_code


def _cmd_report() -> int:
    from cofi_nbtest.report import write_report
    from cofi_nbtest.state import StateError, load_state

    try:
        state = load_state(ROOT, require_exists=True)
        path = write_report(ROOT, state)
    except StateError as exc:
        print(f"nbtest: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {path.relative_to(ROOT).as_posix()}")
    return 0


def _cmd_bless(args: argparse.Namespace) -> int:
    from cofi_nbtest.discover import TargetError, resolve_targets
    from cofi_nbtest.state import StateError, load_state, save_state
    from cofi_nbtest.report import write_report

    try:
        from cofi_nbtest.references import ReferenceError, bless
    except ModuleNotFoundError as exc:
        if exc.name == "PIL":
            print("nbtest: bless requires Pillow in the selected Python environment", file=sys.stderr)
            return 2
        raise

    try:
        notebooks, _ = resolve_targets(ROOT, args.targets)
        state = load_state(ROOT, require_exists=True)
        warnings = []
        for notebook in notebooks:
            folder, inspection = bless(ROOT, notebook, state)
            print(f"blessed {notebook.relative_to(ROOT)} -> {folder.relative_to(ROOT)}")
            metadata = json.loads((folder / "reference.json").read_text(encoding="utf-8"))
            for effect in metadata.get("side_effects", []):
                if effect.get("tracked"):
                    print(
                        f"WARNING: tracked file {effect['kind']} by {notebook.relative_to(ROOT)}: "
                        f"{effect['path']}",
                        file=sys.stderr,
                    )
            for warning in metadata.get("provenance_warnings", []):
                detail = f"{notebook.relative_to(ROOT)}: {warning}"
                warnings.append(detail)
                print(f"WARNING: {detail}", file=sys.stderr)
            if inspection != "available":
                warning = (
                    f"{notebook.relative_to(ROOT)}: side-effect inspection {inspection}. "
                    f"{metadata['warning']}"
                )
                warnings.append(warning)
                print(f"WARNING: {warning}", file=sys.stderr)
        if state.get("last_run") is not None:
            state["last_run"]["bless_warnings"] = warnings
            save_state(ROOT, state)
            write_report(ROOT, state)
    except (TargetError, StateError, ReferenceError, OSError) as exc:
        print(f"nbtest: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from cofi_nbtest.discover import TargetError, resolve_targets
    from cofi_nbtest.state import StateError, load_state, save_state, sha256_file, utc_now
    from cofi_nbtest.report import format_exceedance, write_report
    from cofi_nbtest.tolerances import ToleranceError, load_tolerances

    try:
        from cofi_nbtest.references import ReferenceError, compare, reference_dir
        if args.images:
            from cofi_nbtest.image_review import write_image_reviews
    except ModuleNotFoundError as exc:
        if exc.name == "PIL":
            print("nbtest: validate requires Pillow in the selected Python environment", file=sys.stderr)
            return 2
        raise

    try:
        config = load_tolerances(ROOT)
    except ToleranceError as exc:
        print(f"nbtest: {exc}", file=sys.stderr)
        return 2

    if args.run:
        result = _cmd_run(argparse.Namespace(targets=args.targets, timeout=DEFAULT_TIMEOUT_S, force=False))
        if result:
            return result
    try:
        notebooks, _ = resolve_targets(ROOT, args.targets)
        state = load_state(ROOT, require_exists=True)
        results = {}
        failure = False
        preview_limit = 6
        comparison_started = time.monotonic()
        for notebook in notebooks:
            relative = notebook.relative_to(ROOT).as_posix()
            pointer = reference_dir(ROOT, notebook) / "reference.json"
            reference_before = sha256_file(pointer) if pointer.is_file() else None
            differences, same_environment, source_changes, structural, numeric, severity = compare(
                ROOT, notebook, state, config, args.strict
            )
            reference_after = sha256_file(pointer) if pointer.is_file() else None
            if reference_before != reference_after:
                raise ReferenceError(f"{relative}: reference changed during comparison; validate again")
            status = "no-ref" if same_environment is None else ("changed" if differences else "pass")
            advisory = bool(args.advisory and status == "changed" and not structural)
            results[relative] = {
                "status": status,
                "advisory": advisory,
                "structural": structural,
                "environment_match": same_environment,
                "reference_sha256": reference_after,
                "differences": differences,
                "source_changes": source_changes,
                "severity": severity,
                "numeric_tolerance": None if numeric is None else {
                    "rtol": numeric.rtol,
                    "atol": numeric.atol,
                    "kind": numeric.kind,
                    "source": numeric.source,
                    "reason": numeric.reason,
                    "config_sha256": numeric.config_sha256,
                },
            }
            if args.images and status == "changed":
                review_dir, image_count = write_image_reviews(ROOT, notebook, state)
                results[relative]["image_review_path"] = review_dir.relative_to(ROOT).as_posix()
                results[relative]["image_review_count"] = image_count
            context = "no reference" if same_environment is None else (
                "reference environment" if same_environment else "different environment"
            )
            qualifiers = [context]
            if structural and status == "changed":
                qualifiers.append("structure changed")
            if advisory:
                qualifiers.append("advisory")
            if status == "no-ref":
                print(f"{relative}: no-ref (no blessed reference)")
            else:
                difference_label = "difference" if len(differences) == 1 else "differences"
                print(f"{relative}: {status} ({'; '.join(qualifiers)}; {len(differences)} {difference_label})")
            if numeric is not None:
                print(
                    f"  numeric tolerance: rtol={numeric.rtol:g}, atol={numeric.atol:g} "
                    f"({numeric.kind}, {numeric.source}; config {numeric.config_sha256[:12]})"
                )
            magnitude = format_exceedance(severity)
            if magnitude:
                print(f"  outside tolerance: {magnitude}")
            if args.images and status == "changed":
                print(f"  image review: {results[relative]['image_review_path']}/index.md "
                      f"({results[relative]['image_review_count']} figure pairs)")
            preview = _preview_differences(differences, preview_limit)
            if preview and status != "no-ref":
                print("  representative differences:")
            for difference in preview:
                print(f"  {difference}")
            for change in source_changes[:preview_limit]:
                print(f"  {change} (outputs compared)")
            hidden = len(differences) - len(preview) + max(0, len(source_changes) - preview_limit)
            if hidden:
                print(f"  ... {hidden} more in tools/nbtest/REPORT.md")
            if status != "pass" and not advisory:
                failure = True
        validation_exit_code = 1 if failure else 0
        comparison_duration_s = round(time.monotonic() - comparison_started, 1)
        if state.get("last_run") is not None:
            state["last_run"]["validation"] = results
            state["last_run"]["validation_targets"] = [
                notebook.relative_to(ROOT).as_posix() for notebook in notebooks
            ]
            state["last_run"]["validation_exit_code"] = validation_exit_code
            state["last_run"]["validation_finished"] = utc_now()
            state["last_run"]["validation_duration_s"] = comparison_duration_s
            save_state(ROOT, state)
            write_report(ROOT, state)
        counts = {
            name: sum(result["status"] == name for result in results.values())
            for name in ("pass", "changed", "no-ref")
        }
        print(
            f"\nValidation: {counts['pass']} pass, {counts['changed']} changed, "
            f"{counts['no-ref']} no-ref (exit {validation_exit_code})"
        )
        print("Full details: tools/nbtest/REPORT.md")
    except (TargetError, StateError, ReferenceError, OSError) as exc:
        print(f"nbtest: {exc}", file=sys.stderr)
        return 2
    return validation_exit_code


def _different_values(reference: Any, current: Any, path: str = "") -> List[str]:
    if isinstance(reference, dict) and isinstance(current, dict):
        changes = []
        for key in sorted(reference.keys() | current.keys()):
            label = f"{path}.{key}" if path else str(key)
            changes.extend(_different_values(reference.get(key), current.get(key), label))
        return changes
    if reference == current:
        return []
    old = json.dumps(reference, sort_keys=True, default=str)
    new = json.dumps(current, sort_keys=True, default=str)
    return [f"{path}: {old} -> {new}"]


def _cmd_env(args: argparse.Namespace) -> int:
    from cofi_nbtest.environment import collect_runtime_context, fingerprint_components
    from cofi_nbtest.kernel import runtime_environment

    with runtime_environment(ROOT):
        context = collect_runtime_context(ROOT)
    environment = context.environment
    if args.json:
        print(json.dumps(environment, indent=2, sort_keys=True))
        return 0

    os_release = environment["system"].get("os_release") or {}
    print(f"nbtest mode: {context.mode}" + (f" ({context.image_path})" if context.image_path else ""))
    print(f"environment: {context.environment_id}")
    print(f"Python: {environment['python']['version']} at {environment['python']['executable']}")
    print(
        f"system: {os_release.get('PRETTY_NAME') or environment['system']['system']} "
        f"({environment['system']['machine']})"
    )
    print(f"cofi: {environment['cofi']['version'] or 'not installed'}")
    print(f"packages: {len(environment['packages'])}")
    if not args.diff:
        return 0

    reference_dir = ROOT / "tools" / "nbtest" / "references" / "environments"
    references = sorted(reference_dir.glob("*.json")) if reference_dir.exists() else []
    if not references:
        print("nbtest: no committed reference environments are available yet", file=sys.stderr)
        return 2
    current = fingerprint_components(environment)
    for path in references:
        try:
            reference = json.loads(path.read_text(encoding="utf-8"))
            if reference["environment_id"] != path.stem:
                raise ValueError("environment ID does not match filename")
            changes = _different_values(fingerprint_components(reference), current)
        except (OSError, UnicodeError, ValueError, KeyError, TypeError, AttributeError) as exc:
            print(f"nbtest: cannot compare {path}: {exc}", file=sys.stderr)
            return 2
        print(f"\n{path.stem}: " + ("matches" if not changes else f"{len(changes)} differences"))
        for change in changes[:40]:
            print(f"  {change}")
        if len(changes) > 40:
            print(f"  ... {len(changes) - 40} more")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    from cofi_nbtest.discover import TargetError
    from cofi_nbtest.state import StateError
    from cofi_nbtest.status import render_status

    try:
        print(render_status(ROOT, as_json=getattr(args, "json", False)))
    except (TargetError, StateError, OSError) as exc:
        print(f"nbtest: {exc}", file=sys.stderr)
        return 2
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv in (["-h"], ["--help"]):
        from cofi_nbtest.help import overview_help

        print(overview_help())
        return 0
    parser = argparse.ArgumentParser(prog="nbtest", description="Run and check cofi-examples notebooks.")
    sub = parser.add_subparsers(dest="command")
    status = sub.add_parser("status", help="show whole-repository coverage and latest saved results")
    status.add_argument("--json", action="store_true", help="print versioned, read-only status JSON")
    run = sub.add_parser("run", help="execute notebooks into <name>.nbtest.ipynb next to each original")
    run.add_argument(
        "targets",
        nargs="+",
        help="'all', example folders, notebook paths, or @list (tools/nbtest/<list>.txt)",
    )
    run.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_S,
        help=f"seconds per notebook (default {DEFAULT_TIMEOUT_S})",
    )
    run.add_argument(
        "--force",
        action="store_true",
        help="replace staged notebooks whose saved hash cannot be trusted",
    )
    sub.add_parser("report", help="rebuild tools/nbtest/REPORT.md from saved state")
    bless = sub.add_parser("bless", help="write reviewable references from trusted staged notebooks")
    bless.add_argument("targets", nargs="+", help="notebooks, folders, all or @list")
    validate = sub.add_parser("validate", help="compare staged notebook outputs with references")
    validate.add_argument("targets", nargs="+", help="notebooks, folders, all or @list")
    validate.add_argument("--run", action="store_true", help="execute targets before comparing")
    validate.add_argument("--strict", action="store_true", help="use same-environment tolerances even when environments differ")
    validate.add_argument("--advisory", action="store_true", help="report content differences without failing (structural changes still fail)")
    validate.add_argument("--images", action="store_true", help="write side-by-side figure reviews for changed notebooks")
    env = sub.add_parser("env", help="show the current environment and compare with references")
    detail = env.add_mutually_exclusive_group()
    detail.add_argument("--json", action="store_true", help="print the complete environment document")
    detail.add_argument("--diff", action="store_true", help="compare with committed reference environments")
    args = parser.parse_args(argv)

    try:
        if args.command is None or args.command == "status":
            return _cmd_status(args)
        if args.command == "report":
            return _cmd_report()
        if args.command == "env":
            return _cmd_env(args)
        if args.command == "bless":
            return _cmd_bless(args)
        if args.command == "validate":
            return _cmd_validate(args)

        requirement_errors = _requirement_errors()
        if requirement_errors:
            print(
                f"nbtest: notebook execution requirements cannot import in {sys.executable}:\n"
                + "\n".join(f"  {error}" for error in requirement_errors)
                + f"\n        inspect import paths with: {sys.executable} -m site",
                file=sys.stderr,
            )
            return 2
        return _cmd_run(args)
    except Exception:
        # The run path has already marked a started command aborted in its finally block. Keep the
        # traceback in the terminal rather than duplicating internal diagnostics in state.json.
        traceback.print_exc()
        return 2
