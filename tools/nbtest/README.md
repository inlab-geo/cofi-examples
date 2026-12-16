# Using nbtest

`nbtest` is the developing notebook runner and validation tool for this repository. It runs notebooks into
disposable staged copies, protects those copies from accidental replacement, and records the latest run and its
environment. Local and Apptainer image modes are available. A first local numerical and figure comparison
and reference blessing slice is available; candidate previews and publishing remain future work.

The design and development record live in [`DESIGN.md`](DESIGN.md) and [`STATUS.md`](STATUS.md).
The first repeated-run measurements and current numeric tolerance choices are in
[`TOLERANCE_CALIBRATION.md`](TOLERANCE_CALIBRATION.md).

Run `./nbtest --help` (or `./nbtest -h`) from the repository root for a terminal grid of every implemented
command, the main options and accepted targets. Detailed flags remain available through commands such as
`./nbtest run --help`. The top-level grid includes `mode`, which is handled by the shell launcher.

## Check repository status

Run `./nbtest status` or simply `./nbtest` from the repository root. This read-only view discovers every
notebook in nbtest's scope and shows the **latest** execution and comparison separately. It reports completed
notebooks, failures, timeouts, skipped and pending notebooks; comparison matches, changes and missing references;
active reference pointers, absent or stale references; and notebooks with known review warnings. It lists paths
needing review. A targeted run is labelled as such; notebooks outside it are counted as not selected or not
compared, never silently counted as passes. A whole-suite verdict appears only when both the latest execution
and comparison cover every discovered notebook.

“Blessed” here means an active `reference.json` pointer for the current notebook source in this checkout. The
status command checks its version, snapshot folder and source hash; `validate` verifies the complete snapshot
digest and outputs. It separately counts local reference file changes awaiting review, using Git when available;
an active local pointer is not yet an accepted upstream reference. Known review warnings include reference provenance warnings, tracked file side effects and
unavailable side-effect inspection. Notebook stderr is not classified into a warning count, and an execution
without a cell error does not establish scientific correctness. The status command runs with host Python's
standard library, even when image mode is selected, and does not start Apptainer or rewrite saved state.
It also checks that saved staged outputs still match their source and recorded hashes. Each validation records
the reference pointer it used; if that pointer or `tolerances.json` changes, status says the comparison needs
rechecking. Run `./nbtest validate <target>` to refresh it from existing staged outputs without starting kernels.
Results saved before reference identity was recorded are marked as needing recheck once.
The latest execution and comparison show separate completion times and durations; a comparison-only refresh
does not change the recorded execution time.

`./nbtest status --json` prints the same read-only assessment as versioned JSON (`schema_version: 1`) for a
separate dashboard or archive. It includes the checkout commit when Git is available, generation time, latest
execution and comparison scopes and counts, reference coverage, local reference changes, per-notebook outcomes
and reasons needing review. `null` means a run, comparison or Git inspection is unavailable, rather than a pass.
Capture stdout to a file if needed; nbtest does not publish or schedule this export. Detailed differences stay
in `REPORT.md`, and the full current environment can be obtained with `./nbtest env --json`.

## Choose an environment

```console
./nbtest mode                         # show the selected mode
./nbtest mode image /path/to/inlab.sif # remember an existing image
./nbtest mode local                   # use the active local Python
./nbtest env                          # show the environment ID and summary
./nbtest env --json                   # print complete provenance
./nbtest env --diff                   # compare with committed reference environments
```

Local mode is the default. `mode image` without a path reuses the saved image or prompts once in a terminal;
in noninteractive use it fails clearly if no image is saved. The choice is stored in ignored
`tools/nbtest/.local.json`. `env --diff` reports that no reference environments exist until at least one
notebook has been blessed.

Image mode requires Apptainer for execution and comparison. The launcher uses the host Python standard library
for mode settings and the read-only status view;
execution and environment collection use the image's `python3`. It runs with `--cleanenv` and private empty
Python user-base, IPython and Jupyter configuration directories. On Fedora, redirecting `PYTHONUSERBASE` keeps
image packages in `/usr/local` visible while excluding the bound host user's `~/.local`. The image may keep
its own `PYTHONPATH` (for example, for pygimli). The temporary configuration directories are removed when
the command exits. Run `./nbtest` from the repository root.
The host hashes the selected SIF and caches its SHA-256 in ignored `.local.json` until its file identity
changes. Image runs record that hash in the environment, staged copy and local state. Image blessing checks
that the selected SIF still has the same bytes; an older image run without this provenance must be rerun.
The SIF hash is evidence about the exact image and does not change the package-based environment ID.

## Run notebooks

Run from the repository root with the Python environment whose packages and `cofi` installation you want to
exercise:

```console
./nbtest run examples/nonlinear_curve_fitting/nonlinear_curve_fitting.ipynb
./nbtest run examples/linear_regression
./nbtest run @smoke
./nbtest run all
```

Targets can be `all`, one or more notebook paths, example folders, or `@name` for
`tools/nbtest/name.txt`. Notebooks listed as prerequisites in a folder's `dependencies.txt` are inserted before
the requested target and labelled `prerequisite` in the report. Use `--timeout SECONDS` to change the default
three-hour per-notebook limit.

The original notebook is never changed. Each executed notebook is written beside it as
`<name>.nbtest.ipynb`, with fresh outputs and `metadata.nbtest` describing the attempt. A failed notebook still
gets a staged copy when the kernel stopped cleanly; an interrupted notebook does not.

## Results and file locations

All generated files are ignored by Git:

| File | Purpose |
| --- | --- |
| `examples/<folder>/<name>.nbtest.ipynb` | Executed copy to inspect in Jupyter. |
| `tools/nbtest/state/state.json` | Machine-readable state: trusted staged hashes, supporting details, and the latest run. |
| `tools/nbtest/state/environment.json` | Latest Python, system, package, Git, BLAS/threading and plotting provenance. |
| `tools/nbtest/REPORT.md` | Human-readable summary of the latest run only. |

`environment.json`, `state.json` and `REPORT.md` are written atomically. State and report are refreshed before
execution, after every completed notebook, and when a run completes, is interrupted, or aborts unexpectedly. The
latest run keeps the complete ordered plan, so an interruption shows the active notebook as `interrupted` and
notebooks not reached as `not_run`.

Rebuild the report from saved state without running a notebook or importing notebook-execution packages:

```console
./nbtest report
```

The report includes mode, environment ID, targets, UTC dates, exit code, role, status, duration, failure details
and files created, modified or deleted by each notebook. A change to a Git-tracked file is highlighted as a warning.
Git-ignored files such as `__pycache__/`, the expected staged notebook, and completed atomic temporary files are
not reported as notebook side effects. Side-effect detection is best effort: a zip checkout with no `.git`, or a
worktree whose main repository is unavailable, still runs notebooks and reports that side-effect information is
unavailable.

## First local reference cycle

In an environment that runs the selected notebook (verified with `cofidev` for the reduced-likelihood example):

```console
./nbtest run examples/linear_regression/linear_regression_reduced_likelihood.ipynb
./nbtest bless examples/linear_regression/linear_regression_reduced_likelihood.ipynb
./nbtest validate --run examples/linear_regression/linear_regression_reduced_likelihood.ipynb
```

`bless` writes reviewable files under `tools/nbtest/references/` and never commits them. It requires an intact
successful staged copy, the unchanged original, matching hashes and the recorded environment document. The
per-notebook `reference.json` records provenance and whether Git side-effect inspection was available. Missing
inspection produces a warning in the terminal, report and reference metadata, but does not block blessing.
An editable cofi checkout with uncommitted or untracked files also produces a review warning.
Its environment record identifies the imported package directory, lists up to 20 changed files and stores a
digest of its tracked diff and untracked file contents. Dirty-source references are labelled development
references. Unrelated files outside the imported package do not mark it dirty.
It points to a complete, immutable `snapshots/<sha256>/` folder; an interrupted blessing leaves the previous
reference active. Pillow is required for `bless` and `validate`, but ordinary `run` does not import it.
`validate` checks output structure, numeric text, every rich-output MIME type and whether figures load before
comparing PNG pixels. It prints at most six representative differences per notebook in the terminal and keeps
the complete list in `REPORT.md`. Its final line separates `pass`, `changed` and `no-ref` counts and shows the
validation exit code. The report names execution and validation targets, summaries and exit codes separately;
`./nbtest report` rebuilds these from saved state. A successful execution may still have changed outputs.
Use `./nbtest validate --images <notebook.ipynb>` to write side-by-side reference, staged and amplified
difference PNGs for each paired figure in a changed notebook. The command prints an ignored
`tools/nbtest/diffs/.../index.md` path and adds a link to `REPORT.md`. It does not change the notebooks or
references; omit `--images` during routine comparison to avoid generating figures.
Missing references are `no-ref`, meaning the notebook ran but no blessed reference exists for comparison.
Differences beyond tolerance exit 1 in either environment. `--advisory` explicitly returns 0 for nonstructural
content differences while still reporting them; missing references and structural changes always fail.
`--strict` selects the tighter numeric and image limits
even when the environment differs. References written with the earlier schema must be regenerated by running
the notebook and blessing it again before they can be validated with this version.

## Numerical tolerances

Edit the tracked `tools/nbtest/tolerances.json` to set `rtol` and `atol`. The `same_environment` values apply
when the current environment fingerprint matches the reference; `different_environment` values apply otherwise.
These are environment fingerprints, so a package change on the same machine selects the different-environment
values. The defaults are `1e-6`/`1e-12` and `1e-3`/`1e-8` respectively. Image RMS limits remain 0.5 and 10.

An example that needs a measured exception can have an exact notebook-path override. Set either or both numeric
values for either environment case and include a reason reviewers can assess. For example, add this entry to the
`notebooks` object:

```json
"examples/example_folder/example.ipynb": {
  "reason": "Three repeated runs showed a near-zero value drifting by 2e-9",
  "same_environment": {"atol": 3e-9},
  "different_environment": {"rtol": 0.002}
}
```

Replace the path and reason with observations from that notebook. An override for one case leaves the other
case at its default; an omitted `rtol` or `atol` also inherits the default. The effective values, override
reason and configuration hash appear in the terminal and report. Invalid configuration stops validation before
any `--run` execution. `run` and `bless` do not read the tolerance configuration.

For each aligned number outside tolerance, validation shows the current and reference values, their absolute
difference, the allowance `atol + rtol * abs(reference)`, and the ratio of difference to allowance. For a PNG,
it shows measured RGB RMS, the RMS limit, the ratio, and excess on the 0–255 channel scale. Each notebook also
has a count and worst ratio for numeric and image exceedances. Counts are output comparisons, not independent
scientific quantities; a value printed in several places can appear several times. Text, output structure and
unloadable images have no meaningful numeric distance and are reported separately. A large ratio near a zero
reference should be read with its absolute difference and scientific context, not as a percentage error.

## Checking scientific results

Output comparison detects changes in what a notebook already displays; it cannot inspect every in-memory result.
Validation does not require changes to example notebooks. Generated files are currently listed as side effects;
their contents are not compared with references. See `DESIGN.md` for the coverage boundary and the planned
read-only artifact pilot.

This is an initial slice: machine-dependent text exclusions, annotated staged notebooks, optional candidates,
full smoke coverage and `publish` have not been implemented yet. The scheduled Ceres validation system does not
use these references yet.

## Protecting staged work

Before starting a kernel, `run` checks every selected staged notebook against its saved SHA-256. It checks the
same hash again immediately before atomic replacement, so an edit made while the command is running is left
unchanged and reported as `StagedConflict`. It also refuses a staged file that was created before state tracking.
Review or copy out any work you need, then explicitly replace it with:

```console
./nbtest run --force <targets>
```

`--force` permanently replaces the listed staged files. It is reported in the terminal but is not saved as
state, and it does not suppress notebook failures.

If `state.json` is corrupt or uses an unsupported schema, execution stops before a kernel starts. Preserve both
state and staged notebooks: restore the state file from a backup or use the compatible/newer nbtest version.
Do not delete state and blindly use `--force`, because state is what distinguishes generated output from
unpublished edits. Two concurrent `nbtest run` processes are unsupported: atomic writes prevent partial files,
but the last state writer wins and the next hash preflight safely rejects any mismatch.

State schema 1 allows additive fields without a version bump, and rerunning a notebook preserves fields it does
not own. A future incompatible schema change must include a migration; deleting state is not an upgrade path.

## Exit codes

| Code | Meaning |
| ---: | --- |
| `0` | Run succeeded, blessing completed, or validation found no failing differences. |
| `1` | A notebook failed or timed out, or validation found a failing difference. |
| `2` | Usage, target, state, dependency or unexpected setup error. |
| `130` | Interrupted with Ctrl-C. |

Changed results return 1 by default in both environment cases. `validate --advisory` returns 0 for content
differences, while missing references and structural changes still return 1. `validate --strict` selects the
tighter same-environment limits regardless of the current environment fingerprint.
For `validate --run`, the report's execution exit code describes whether notebooks ran; its separate validation
exit code describes whether the saved outputs matched references. A plain `run` has no validation outcome.
