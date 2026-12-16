"""A compact command guide for the top-level nbtest help screen."""

import shutil
import textwrap


COMMANDS = (
    ("./nbtest", "Show the repository health dashboard."),
    ("./nbtest status", "Show counts, results and review work."),
    ("./nbtest status --json", "Print versioned dashboard JSON."),
    ("./nbtest mode", "Show the selected execution mode."),
    ("./nbtest mode local", "Use the active local Python environment."),
    ("./nbtest mode image [PATH.sif]", "Use an Apptainer image; reuse the saved path if omitted."),
    ("./nbtest env", "Show the current environment summary and ID."),
    ("./nbtest env --json", "Print complete environment provenance."),
    ("./nbtest env --diff", "Compare with reference environments."),
    ("./nbtest run TARGET...", "Execute into staged notebook copies."),
    ("./nbtest validate TARGET...", "Compare saved staged outputs with references."),
    ("./nbtest validate --run TARGET...", "Execute notebooks, then compare their outputs."),
    ("./nbtest bless TARGET...", "Write reviewable references from successful runs."),
    ("./nbtest report", "Rebuild REPORT.md from the latest saved state."),
)

OPTIONS = (
    ("run --timeout SECONDS", "Set the per-notebook limit; default 10800 s."),
    ("run --force", "Replace staged copies whose saved hashes cannot be trusted."),
    ("validate --strict", "Use the tighter same-environment tolerances."),
    ("validate --advisory", "Report content changes without failing; structural changes and missing references still fail."),
    ("validate --images", "Write ignored reference, staged and difference figure previews."),
)


def _grid(rows, width):
    left_width = 36
    right_width = width - left_width - 7
    border = "+" + "-" * (left_width + 2) + "+" + "-" * (right_width + 2) + "+"
    lines = [border]
    for row_number, (left, right) in enumerate(rows):
        left_lines = textwrap.wrap(left, left_width) or [""]
        right_lines = textwrap.wrap(right, right_width) or [""]
        for index in range(max(len(left_lines), len(right_lines))):
            first = left_lines[index] if index < len(left_lines) else ""
            second = right_lines[index] if index < len(right_lines) else ""
            lines.append(f"| {first:<{left_width}} | {second:<{right_width}} |")
        if row_number == 0:
            lines.append(border)
    lines.append(border)
    return "\n".join(lines)


def overview_help():
    """Show implemented commands, including mode handled by the shell launcher."""
    width = max(70, min(shutil.get_terminal_size((100, 24)).columns, 110))
    return "\n".join((
        "nbtest - run and compare cofi-examples notebooks",
        "Usage: ./nbtest [command] [options] [targets]",
        "",
        _grid((("Command", "What it does"),) + COMMANDS, width),
        "",
        "Useful options:",
        _grid((("Option", "What it does"),) + OPTIONS, width),
        "",
        textwrap.fill("TARGET: one or more notebook paths or folders, all, or @smoke (a saved target list).", width),
        textwrap.fill("Run from the repository root with the intended Python environment active.", width),
        textwrap.fill("For detailed flags: ./nbtest run --help (or status, validate, bless, env, report).", width),
    ))
