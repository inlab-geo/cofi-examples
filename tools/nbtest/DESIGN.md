# nbtest design

nbtest is a local, terminal-driven tool that runs the cofi-examples notebooks and checks whether they still
reproduce their reference numbers and figures. It replaces `tools/run_notebooks/`.

Status: design agreed 2026-11-25; slices 1, 2A and 2B are implemented. Local reference and comparison pilots
cover several notebooks; reviewed corpus coverage, candidate previews and publishing remain.
See `STATUS.md` for progress and open items.
A shared copy of this design (with a data-flow diagram) is at
https://claude.ai/artifact/MPVJxUG6bSMCocTL1Yy6CN — this file is the source of truth if they differ.

## Use cases

- **Maintainers** review notebook and reference changes, including the recorded environment, before publishing
  them to cofi-examples. They may rerun and re-bless a notebook in any environment when a reviewed replacement is needed.
- **Contributors** run, compare and bless notebooks in their own environments. Local blessing creates reviewable
  reference files with complete provenance; it does not require Ceres or a preapproved environment.
- **An external user ("Bob")** has installed cofi locally, clones cofi-examples and wants one command that runs
  every notebook and tells him whether he gets the reference results. He has no Apptainer image and different
  package versions.
- Results most often stop matching because a Python package was updated, so every run records the full
  environment and the report shows what changed.

## Commands

All commands go through the `./nbtest` wrapper at the repo root. Targets: `all`, an example folder, one or more
`.ipynb` paths, or `@<list>` (a file of paths, e.g. `tools/nbtest/smoke.txt`).

| Command | Reads | Writes | Notes |
| --- | --- | --- | --- |
| `status` (also bare `./nbtest`) | notebook paths, `state.json`, active reference pointers, `tolerances.json` | nothing | Immediate whole-repository coverage and latest-run health; detects stale saved outputs and comparison context without executing notebooks or verifying full snapshots. Runs on host Python even in image mode. |
| `run` | original notebooks | `<name>.nbtest.ipynb` next to each original | Never modifies the original notebook. Refuses to overwrite a staged notebook with unpublished edits unless `--force`. Updates `state.json` and `REPORT.md` after every notebook. |
| `validate` | staged notebooks, `references/`, `tolerances.json` | `state.json`, `REPORT.md` | `--run` runs first. Matching reference fingerprints select tight limits; another fingerprint selects broader limits. Changed results fail by default; `--advisory` explicitly permits nonstructural differences. `--strict` selects tight limits in either environment. |
| `bless --candidate` | staged notebooks | ignored `candidates/` | Optional local preview; does not change committed references. |
| `bless` | staged notebooks | `references/` | Anyone may create reviewable references from a successful local or image run with complete provenance and matching hashes. Records the environment ID and source notebook hash; never commits or pushes. |
| `publish` | staged notebooks | original notebooks | Both modes. Strips nbtest annotations and tags, stamps mode + environment fingerprint id into notebook metadata, copies over the original. Refuses if the original changed since `run`. Never commits. |
| `report` | `state.json` | `REPORT.md` | Rebuilds the report without running anything. |
| `mode` | `.local.json` | `.local.json` | `mode local`, `mode image [path.sif]`, `mode` shows the current mode. |
| `env` | current environment | stdout | `--diff` compares with the reference environments in `references/environments/`. |

Typical use:

```console
$ ./nbtest validate --run all                      # local comparison
$ ./nbtest bless examples/fmm_tomography           # local references for review
$ ./nbtest publish examples/fmm_tomography
```

For an optional image comparison, use `./nbtest mode image ~/images/inlab.sif` followed by
`./nbtest validate --run <target>`.

## Modes

- **local** (default): runs in the Python environment nbtest is started from.
- **image**: execution, comparison, blessing and environment collection run inside an Apptainer image via
  `apptainer exec`; `mode`, `status` and help are host-side.
- Mode says where notebooks execute; neither mode needs approval to bless. The environment ID and complete
  environment document identify the result's origin. Each comparison records its own runtime environment.
- `mode image <path.sif>` stores the path in `tools/nbtest/.local.json` (gitignored, per clone). `mode image`
  without a path reuses it; if none is stored or the file is gone it asks once; with no terminal it errors with
  instructions.
- Every command prints a banner, e.g. `nbtest mode: image (/path/inlab.sif)` or
  `nbtest mode: local (Python 3.14.10, cofi 0.2.12)`.
- The host hashes the selected `.sif` before image commands and caches the digest in ignored `.local.json` until
  its path or file identity changes. A run records that hash in environment, state and staged metadata. Blessing
  requires the selected image's current hash to match the run. Image construction remains outside nbtest.
- The shell wrapper handles `apptainer exec`; a host Python standard-library helper reads and writes the
  versioned `.local.json` setting. Notebook execution and environment collection use the image's Python and
  packages, regardless of the host's scientific Python environment.

## Staged notebooks

- `run` writes `examples/<dir>/<name>.nbtest.ipynb` next to the original. The pattern `*.nbtest.ipynb` is
  gitignored and skipped by notebook discovery.
- Notebooks execute with their own folder as working directory (relative data paths keep working), the same
  folder a user gets when opening the staged copy in Jupyter.
- `run` records the hash of the original in the staged notebook's `metadata.nbtest` and (from slice 2) the hash
  of the staged file as written in `state.json` — not inside the staged file, which cannot contain its own hash.
  If the staged copy was edited since, `run` refuses to overwrite it (`--force` overrides). Its hash is checked
  again immediately before atomic replacement, so an edit made while an earlier notebook is running is also
  preserved and reported as a conflict. Trusted original/staged provenance changes only when a staged copy was
  actually written. If the original changed since, `publish` refuses and also verifies the original hash stored
  inside the staged notebook.
- Before running, all code-cell outputs are cleared, so cells after a failure never keep the original's
  committed outputs. The staged copy gets the same file permissions as its original.

## References

Committed in `tools/nbtest/references/`, mirroring repo paths, one folder per notebook (name without `.ipynb`):

```
references/
├── environments/<id>.json                   # each environment some notebook was blessed in
└── examples/fmm_tomography/fmm_tomography/
    ├── reference.json                       # atomic pointer, source hash, environment ID, side effects
    └── snapshots/<sha256>/                  # immutable payload, checked before comparison
        ├── environment.json                 # complete blessing provenance
        ├── cells.json                       # source hashes, output order, text and image metadata
        └── fig_<cell>_<n>.png               # figures, downscaled to 400 px
```

- Each notebook's references record the blessing environment ID and source notebook hash. Its complete
  environment document is committed alongside the references. Re-blessing one notebook in another environment
  changes only that notebook's reference environment.
- `reference.json` records side-effect inspection as `available`, `unavailable` or `unknown`. `unavailable`
  means the latest run recorded a failed Git check for this notebook; `unknown` means its staged copy came from
  an older run, so the latest run cannot establish what was checked. The latter two include this review warning:
  "Side-effect inspection was not confirmed for this notebook; generated or changed files may be missing from
  the report. Review files created by the notebook before accepting this reference."
- When inspection is available for the staged run, `reference.json` also carries the detected side-effect paths,
  change kinds and Git-tracked flags. Blessing prints a warning for tracked changes.
- An editable cofi checkout reported as dirty also produces a review warning in `reference.json`, the terminal
  and `REPORT.md`. It does not prevent local blessing.
- The first local implementation stores output text in `cells.json` and decodable figures as 400-pixel PNGs.
  It uses a shared extractor for blessing and comparison. Text comparison aligns numeric tokens by surrounding
  text before applying the documented tolerances; later work will add the planned machine-dependent exclusions,
  richer annotations and broader notebook coverage.
- Blessing builds a complete immutable snapshot in ignored `state/`, moves it into `snapshots/`, then atomically
  replaces `reference.json`. An interruption before that last write leaves the previous complete snapshot active;
  validation verifies the snapshot digest before reading outputs. Older snapshots can be reviewed and pruned
  separately after the new reference is accepted.
- Anyone may generate these files locally. Only a GitHub user with write access may publish them directly to
  the upstream repository; fork contributors may submit them for review. Reference changes become official when
  a write-access maintainer merges them. Review covers the notebook, results and environment provenance.
- A separate validation system may later call nbtest and inspect committed references and provenance. Its
  schedule, runner and replacement policy are outside this project. nbtest itself never silently rewrites references.
- Optional local previews live under ignored `tools/nbtest/candidates/`. Staged notebooks, state, reports and
  diffs are also local; the reviewable references above are committed with the notebooks.
- Compact extracts rather than full notebook copies: ~5–8 MB for all ~200 figures versus 48 MB, readable diffs.
- The published notebooks on GitHub/Colab still show full outputs; they are independent of the references.

## Environment fingerprint (`environment.json`)

Written for every run (`tools/nbtest/state/environment.json`, local) and committed on bless as
`references/environments/<id>.json`. Contains:

- Python version and interpreter path; OS release, kernel, architecture, CPU
- effective Python user-site setting, user base and user-site path (diagnostic; excluded from the stable ID)
- container: Apptainer or not, `.sif` path and SHA-256 at execution
- every installed distribution with version; for git installs the commit from `direct_url.json`
  (`vcs_info.commit_id`); for editable cofi, the live Git commit, dirty flag, changed paths and dirty-content
  digest scoped to the imported package (dist-info metadata can be stale for editable installs)
- BLAS/LAPACK backend and thread counts in effect (`threadpoolctl` if available); relevant env vars
- matplotlib version, backend, FreeType version, default font
- cofi-examples commit + dirty flag; cofi version
- the environment ID, e.g. `env-3f9a1c2b7d40`

The **environment ID** is a hash over what can change a notebook's numbers or figures while the notebook itself is
unchanged: Python implementation and version; OS family and CPU architecture; every installed distribution and
version; cofi's version, VCS commit and source commit/dirty flag plus dirty-content digest when applicable; BLAS/LAPACK libraries, versions, runtime CPU
kernel and thread counts in effect; matplotlib and FreeType versions. It excludes the cofi-examples commit and dirty
flag (the code under test, not the environment), paths, host names, the host kernel release (inside a container it
is the host's), CPU count, mode, image path, SIF SHA-256 and the matplotlib backend of nbtest's own process (the kernel always
uses the inline backend). The same environment must keep the same ID across commits, notebook edits and shell
variables such as `MPLBACKEND`.

`env --diff` and the top of `REPORT.md` show only what differs from the reference.

## What is compared

Notebook output bundles are compared by default: numbers in displayed text, figures, errors and which cells
produce output. This does not cover every in-memory array or generated file, and a successful run does not prove
that a displayed result is scientifically correct.

### Scientific coverage boundary (2026-12-02)

An audit of the 39 checked-in notebooks found 545 saved output records, including 197 PNGs and 28 rich HTML or
Markdown values. Four notebooks have no saved outputs. These counts describe checked-in copies, not fresh runs.
The current reference set covers one notebook. Generic comparison can miss changes hidden by truncated object
displays or 400-pixel figure reduction; it can also flag harmless progress text or HTML formatting changes.
Side-effect detection records file paths but does not compare generated file contents. References preserve prior
behavior and require scientific review before acceptance.

Do not change example notebooks to serve the validator. A pilot that added an assertion and named output cell
was reverted at the maintainer's request. Future scientific checks must read existing staged outputs or generated
artifacts outside the notebook. A later file-producing pilot should establish which artifact contents need
checking. Keep the numeric policy in `tolerances.json`; do not add a second configuration format until a concrete
pilot needs one. In-memory results that a notebook never exposes cannot be verified by output comparison.

- **Cell matching:** unchanged code cells are anchored by source hash, with edited cells paired by order within
  gaps; cell ids are only a hint,
  because nbformat assigns random ids when reading the 15 notebooks still in nbformat 4.4. Edited code cells are
  compared and labelled. An edit whose
  results still match may pass with the source change reported; changed results require reference review. New or
  removed output in an edited cell also requires reference review.
- **Opt-out (superseded 2026-12-02):** the `nbtest-skip` cell tag edits the notebook, which is not allowed.
  Opt-outs live in tracked config keyed by notebook path, code-cell ordinal and source hash (see `STATUS.md`).
- **Numbers:** text outputs are tokenised into words and numbers and aligned against the reference with a diff
  algorithm, not by position. Numbers inside names are ignored (`np.float64`, `x2`, `v1.0`). "Text changed" is
  reported separately from "value changed".
- **Measured comparison hygiene (started 2026-12-04):** collapse tqdm-style intermediate
  frames while keeping completed and final counts; mask object addresses, xarray section
  UUIDs and transient import/kernel paths; compare HTML and Markdown text with numeric
  tolerances; compare PNG pixels instead of duplicate figure repr text. Both stdout and
  stderr retain substantive content. See `COMPARISON_HYGIENE.md` for repeat-run evidence.
  Further exclusions need concrete runs; broad suppression of stderr or all numbers
  followed by seconds could hide scientific results, including travel times and receiver
  functions.
- **Version-only output:** across different recorded environments, ignore a stdout cell containing
  only package-version lines when every printed version matches that run's saved environment document,
  package names and order match the reference, and the code-cell source is unchanged. The original
  output stays in the reference. Saved environment documents retain the versions; `env --diff`
  shows changes for the currently selected runtime.
  Same-environment runs, mixed scientific text, unrecorded versions and unavailable run provenance
  keep their normal output comparison.
- **Figures:** an original image dimension change greater than one pixel is structural. For at most
  one-pixel original render drift, thumbnail rounding may change a 400-pixel comparison dimension by
  up to two pixels; align that candidate thumbnail to the reference size before the existing visible
  RGB and alpha RMS checks. Larger size changes remain structural. Pillow decodes and resizes figures.
- **Tolerances:** fixed defaults, strict when the current environment ID equals the notebook's reference
  environment ID and loose otherwise. Cross-environment differences are reported for review. No environment
  allowlist blocks blessing.

| | Same environment as reference | Different environment |
| --- | --- | --- |
| Numbers `rtol` / `atol` (`numpy.isclose` rule) | 1e-6 / 1e-12 | 1e-3 / 1e-8 |
| Figures, RMS | 0.5 | 10 |

## Statuses

| What happened | Same environment as reference | Different environment |
| --- | --- | --- |
| Notebook raised an error | failed | failed |
| Required package not installed | cannot happen (same packages) | skipped (missing: …) |
| Figure or output added or removed | failed (structure changed) | failed (structure changed) |
| Number or figure beyond tolerance | changed, counts as failure | changed, counts as failure |
| Changed result in an edited code cell | changed; may be blessed locally | changed; may be blessed locally |
| Edited code cell, same result | pass; source edit reported | pass; source edit reported |
| Runtime environment differs from reference | not applicable | use broader configured tolerances |
| New warning on stderr | reported | reported |
| No reference | no-ref; may be blessed locally | no-ref; may be blessed locally |
| Everything within tolerance | pass | pass |

- A package is "missing" (skipped) only if its top-level module is **listed in
  `tools/nbtest/optional_packages.txt`** and is not installed at all (`importlib.util.find_spec`; in local mode the
  kernel is verified to run nbtest's own Python). Any other `ModuleNotFoundError` is a failure: a typo
  (`numpyy`), a deleted local helper module, or a submodule of an installed package (e.g. `cofi.xyz`).
- `validate` reports changed, missing and stale references. `--strict` is an optional tighter check in any
  environment. A PR containing local references may be reviewed and merged without a Ceres run.
- `--advisory` returns success for nonstructural content differences while retaining a visible `changed` status;
  the default exit status fails on changed results in either environment.
- Blessing requires an `ok` staged result, matching original/staged hashes and a complete environment document
  whose ID matches run state and the staged notebook stamp. The blessing command automatically checks the
  latest run for side-effect inspection of each selected staged notebook. If the notebook was in that run and
  inspection failed, it warns that file changes may have been missed. If the staged notebook belongs to an
  older run, inspection status is unknown and receives the same warning. The warning appears in terminal output,
  `REPORT.md` and committed per-notebook reference metadata. It does not block blessing. No environment ID or
  execution mode is excluded. A later reviewed re-blessing may replace selected references.
- Sampler notebooks get no special handling. After the first bless, validating again in the same environment
  reveals non-deterministic notebooks; fix with a seed or `nbtest-skip`.

## Reviewing and fixing failures

The current `validate --images` option writes side-by-side reference, staged and amplified visible/alpha
difference PNGs to ignored `tools/nbtest/diffs/<notebook>/`, with an `index.md` for review. It creates
these only for changed notebooks requested in that validation and leaves the original, staged copy and
reference unchanged. The panels cover all paired figures in that notebook so reviewers can see context.

The following staged-notebook annotations remain a later design step:

- a summary cell at the top listing problem cells;
- a markdown cell directly above each problem cell: reference vs new values, figure RMS, links to reference and
  difference images in `diffs/`; JupyterLab alert styling (red = failed, amber = changed);
- tags: `nbtest-annotation` on inserted cells, `nbtest-failed` / `nbtest-changed` on the problem cell.

`REPORT.md` currently lists full output differences and links to generated figure panels when requested.
The planned annotations must retain the staged copy's run hash and preserve the existing trust checks;
they are not implemented yet.

## Running notebooks

- Execution uses `nbclient` directly (papermill is not needed). nbtest's own requirements (nbclient, nbformat,
  matplotlib, Pillow, optionally threadpoolctl) are listed in the README; missing ones give a clear message.
- **Private kernel:** all notebooks request kernel `python3`, which Jupyter resolves through user kernelspecs and
  which may point at any Python. nbtest registers a temporary kernelspec in its own `JUPYTER_PATH` whose argv is
  `[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]` under a unique name (not `python3`)
  and always uses it. It checks the kernel's `sys.prefix` and unresolved `sys.executable` match nbtest's own
  (never compare `realpath`: a venv `python` is a symlink to the system interpreter). If `ipykernel` is not
  importable in that Python, nbtest stops with a clear message.
- **Image-mode isolation:** `apptainer exec --cleanenv`, the image's `python3`, a private empty
  `PYTHONUSERBASE`, private `IPYTHONDIR` and `JUPYTER_CONFIG_DIR`, a private `MPLCONFIGDIR`, the repo
  bind-mounted, and an entry script that puts nbtest on `sys.path`. Do not set `PYTHONNOUSERSITE`:
  Fedora 42 then hides image-owned `/usr/local` packages as well as the host user site. Do not override
  `PYTHONPATH`; the image sets it for pygimli. The wrapper checks it is at the repo root.
- **Determinism (both modes):** `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` = 1,
  `PYTHONHASHSEED=0`. **Never set `MPLBACKEND`** in the kernel's environment: with `MPLBACKEND=Agg` the kernel
  does not use the inline backend and `plt.show()` produces no `image/png` outputs at all (verified 2026-11-25
  with nbclient 0.11.0: 1 figure without it, 0 with `Agg`). Plot settings are pinned through the private
  `MPLCONFIGDIR` (a matplotlibrc without a `backend` line) instead.
- **Discovery:** `.ipynb` exactly one folder below `examples/` and `tutorials/` (excludes `archived/`), skipping
  `*.nbtest.ipynb`.
- **Within a folder notebooks run sequentially**; different folders may run in parallel. Order: the entries of
  the folder's `dependencies.txt` (if any) in their order, then the remaining notebooks alphabetically.
- **Prerequisites:** selecting a single notebook in a folder with `dependencies.txt` first runs the listed
  prerequisites (those listed before it, if it is itself listed), so it works on a fresh clone where generated
  files (e.g. vtem_max's `kriging_surrogate_model.pkl`) do not exist yet. They are shown as prerequisites in the
  report.
- **In place:** notebooks execute in their own folder, as when the staged copy is opened in Jupyter. The folder is
  snapshotted before and after; files a run created or modified are reported, with a warning when a tracked file
  changed (e.g. vtem_max's `three_survey_lines_lhs.npy`, which differs on every run unless seeded).
  Side-effect reporting is best effort: without readable Git metadata the notebook still runs and its report says
  side effects are unavailable. See `STATUS.md` for the vtem_max file chain.
- **Timeouts:** nbclient's `timeout` applies **per cell**, not per notebook. nbtest sets a per-cell timeout and
  also enforces a wall-clock timeout per notebook with its own watchdog; default **3 hours** per notebook
  (`--timeout`). After a timeout or Ctrl-C the kernel is shut down (killed if it does not stop within 60 s);
  no `ipykernel` processes may be left behind. Further Ctrl-C presses during shutdown are ignored.
- Each notebook runs in a worker thread with its own event loop, so nbclient cannot install its own SIGINT
  handler (which would swallow Ctrl-C and continue with the next notebook).
- **Kernel process output** (the kernel's own stdout/stderr, not notebook outputs) goes to a temporary log and
  is shown, minus ipykernel's harmless "running over TCP without encryption" warning, only when a kernel dies.
- Staged notebooks and `state.json` are written atomically: a temporary file whose name does not end in `.ipynb`,
  then rename. This holds for failures and Ctrl-C too.
- **Old runner interaction:** `tools/run_notebooks/run_notebooks.py` executes every `*.ipynb` in a folder, so
  while both tools exist it would also execute and overwrite staged `*.nbtest.ipynb` copies. The old tools are
  not changed during the build; delete staged copies before using the old runner.

## Files and layout

```
cofi-examples/
├── nbtest                          # wrapper: mode handling, apptainer exec, then python -m cofi_nbtest
├── examples/<dir>/<name>.ipynb     # original, committed
├── examples/<dir>/<name>.nbtest.ipynb   # staged copy (gitignored)
└── tools/nbtest/
    ├── DESIGN.md  STATUS.md  AGENTS.md  README.md
    ├── smoke.txt                   # smoke-test notebook list
    ├── cofi_nbtest/                # cli, discover, runner, compare, annotate, state, report, env
    ├── references/                 # committed
    ├── candidates/                 # gitignored: local proposed reference extracts
    ├── state/                      # gitignored: state.json, environment.json of the last run
    ├── REPORT.md                   # gitignored, generated from state.json
    ├── diffs/                      # gitignored: reference / new / difference images
    └── .local.json                 # gitignored: mode and image path
```

The internal package is `cofi_nbtest` because the name `nbtest` is taken on PyPI (an unrelated project); the
command and tag names are still `nbtest`.

## Scope

In scope: notebooks one folder below `examples/` and `tutorials/` (39 on `main` on 2026-11-25; 44 after
merging `main` on 2026-12-02, which added `variational_inference` and three paper-derived tutorials).

Out of scope: Docker (Apptainer only); building images and the `inlab-apptainer` definitions;
`cofi-paper` marimo notebooks (own `build.sh`); standalone example `.py` scripts (`tools/validation/` keeps
testing them); statistical sampler checks, named `record(...)` values (later, if needed).
Integration with Ceres or another scheduled validation system is out of scope. This project provides commands
and committed references with provenance for that system to use after its separate redesign. Locally blessed
references may be reviewed and merged without waiting for a scheduled run.

## Decision log

| Decision | Reason |
| --- | --- |
| Local, terminal tool; no CI (temporarily superseded 2026-12-01 and restored 2026-12-02) | Complete the local nbtest commands and references first; redesign scheduled validation separately. |
| Apptainer only, no Docker | The team uses Apptainer; image choice is just a `.sif` path. |
| Reference image = the `.sif` used to bless, recorded by name + sha256 (superseded 2026-11-26: the reference is the blessed environment ID; the `.sif` name + sha256 are still recorded in image mode) | Keeps nbtest independent of how images are built; `.def` issues are handled elsewhere. |
| `nbtest mode local|image`, remembered in `.local.json` | Local by default for Bob; image is handy for maintainers; banner prevents surprises. |
| References committed in git, separate from the notebooks | Bob must be able to validate after cloning; notebooks are actively edited, so they cannot be the reference. |
| Compact extracts instead of full notebook copies | Repo size (already ~464 MB packed) and readable diffs. |
| `environment.json` is the only provenance | Mismatches are almost always caused by updated Python packages; it records exactly that. |
| Everything compared; `nbtest-skip` cell tag to opt out (superseded 2026-12-02: opt-outs live in tracked config) | Notebooks must not be edited to serve the validator. |
| Fixed tolerances per mode, no config (superseded 2026-12-02) | Repeated runs established a need for reviewable per-notebook numeric exceptions while retaining global defaults. |
| `changed` is a warning in local mode, failure in image mode (superseded 2026-12-02: failure in both environments by default) | Different package versions receive broader numeric and image limits; differences beyond them remain visible failures. Explicit `--advisory` is available for exploratory comparison. |
| Figure/output added or removed always fails | Usually a silently broken plot cell. |
| Staged copy next to the original, annotated in place | Users review and fix directly in the staged notebook; relative paths keep working. |
| `publish` in both modes, stamped | Does not block anyone; makes the origin of published outputs visible. |
| No special sampler handling (revised 2026-12-02: seeds are not an option; genuine samplers get reviewed config entries) | A second run in the same environment exposes non-determinism. |
| Internal package `cofi_nbtest` | `nbtest` is taken on PyPI. |
| Review fixes 3–10 adopted (2026-11-25) | Tokenised number alignment, explicit timing exclusions only, source-hash cell matching, compare edited cells, publish guard, sequential per folder, nbclient + clear deps, figure-size handling. |
| `dependencies.txt`: listed first then alphabetical, sequential per folder; prerequisites auto-run for single-notebook targets; run in place and report created/modified files; add `caber_preprocessing.ipynb` to vtem_max's list (2026-11-25) | vtem_max notebooks pass files to each other; a fresh clone lacks generated files; in-place matches editing the staged copy; `caber_inversion` only worked because its input is committed. |
| Correction (2026-11-25): do not set `MPLBACKEND=Agg`; enforce a per-notebook wall-clock timeout on top of nbclient's per-cell timeout | Both verified empirically: `Agg` removes all inline figures; nbclient's `timeout` is per cell. |
| No test framework (pytest suite) for nbtest itself (2026-11-25) | Maintainer decision; nbtest is verified by acceptance runs on the smoke set, a before/after side-effect check and the old runner as an oracle. |
| `dependencies.txt` entry naming a missing notebook → error; paths outside the scope → error (2026-11-25) | A typo must not silently change the order; scope stays examples/ and tutorials/. |
| Default notebook timeout 3 hours (2026-11-25) | Maintainer decision. |
| Kernel process output to a log shown only when a kernel dies (2026-11-25) | Hides ipykernel's per-kernel warning noise but keeps crash information. |
| Only packages in `optional_packages.txt` can be "skipped (missing)" (2026-11-25) | Independent review showed any unresolvable import (typo, deleted helper) was silently skipped with exit 0. |
| Staged-file hash kept in `state.json` (slice 2), not inside the staged notebook (2026-11-25) | A file cannot contain its own hash; a blanked-field hash breaks when nbformat changes. |
| `dependencies.txt` stays a flat per-folder list, even though single vtem_max targets then also run `caber_preprocessing` (2026-11-25) | Simplicity over precision; costs run time only for single-notebook targets. |
| Not adopted (2026-11-25): `env --requirements` for Bob; image-hash refusal was superseded by the 2026-12-14 provenance decision | `env --requirements` remains out of scope. Once the maintainer requested exact image provenance, image blessing was required to use the same SIF bytes as its staged run; blessing in other environments remains available after a rerun. |
| Slice 2A state is a cumulative notebook registry plus one latest-run record; `REPORT.md` shows only the latest run (2026-11-26) | Trusted staged hashes must survive targeted runs, while the report should not present old notebooks as part of the current command. Role and status live only in the ordered latest-run list; side effects also live only with that run. |
| A staged notebook without a recorded hash, or whose hash changed, is refused unless `run --force` is explicit (2026-11-26) | Slice 1 staged files and user-edited staged files cannot safely be distinguished without state. The refusal explains the one-time upgrade friction. |
| Slice 2A uses minimal state checks and no lock: parse JSON, check schema version and core containers; concurrent runs are unsupported and last writer wins (2026-11-26) | State protects staged edits and must be preserved. Atomic writes prevent corruption, and a later hash mismatch fails safely with instructions to inspect the staged copy before considering `--force`. |
| Run side effects retain only path, created/modified/deleted kind and Git-tracked flag; ignored untracked files are omitted; detection is best effort (2026-11-26) | Detection hashes are temporary implementation data, omitting ignored files prevents `__pycache__/` noise, and a zip checkout or inaccessible worktree metadata must not prevent notebook execution. |
| Slice 2A review hardening: re-check staged hashes at atomic replacement, update trusted provenance only after a write, preserve unknown record fields, ignore repeat Ctrl-C during cleanup (2026-11-26) | Prevents mid-run edits and stale original/staged pairs from becoming trusted, keeps additive future state compatible, and preserves accurate interrupted state. |
| State-format evolution: additive fields keep schema 1; breaking versions ship a migration and never instruct users to delete state (2026-11-26) | State is the only evidence distinguishing generated staged copies from unpublished edits. Deleting it turns safe recovery into a destructive `--force` guess. |
| Ceres image preflight passed (2026-11-26): Fedora 42 image has Git and resolves both directories of the linked worktree through the default home bind | Tracked side effects, including vtem_max's `.npy`, remain detectable without a special Git bind for the agreed Ceres layout. Recheck if the worktree moves outside the bound home. |
| Reference environment = the environment each notebook was blessed in, identified by its environment ID; `bless` allowed in any mode; strict tolerances and `changed`-as-failure apply when the current environment ID matches the notebook's reference, loose otherwise; mode only says where notebooks execute and is not verified (2026-11-26) | Apptainer is the expected reference but must not be the only one: a CPU-specific build bug in the image would otherwise block blessing new results. Per-notebook environment IDs allow re-blessing one notebook elsewhere. |
| The environment ID covers only what can change results while notebooks are unchanged; it excludes the cofi-examples commit/dirty flag, paths, host kernel release, mode, image path and nbtest's own matplotlib backend (2026-11-26) | Measured on the 2B.1 draft: a notebook edit, an unrelated commit or `MPLBACKEND` in the shell each changed the ID of an unchanged environment, which would make every commit look like a new reference environment. |
| `bless` allowed in any mode (restricted on 2026-12-01; unrestricted local blessing restored 2026-12-02) | Any contributor working on an important notebook should be able to capture reproducible results with complete environmental provenance. |
| Differences in edited cells never fail (superseded 2026-12-01; revised 2026-12-02 to local blessing and review) | A source edit cannot bypass comparison; changed results need a reviewed reference update, which may come from a local environment. |
| Ceres validation compares an exact proposed revision and never updates references (proposed 2026-12-01; removed from nbtest scope 2026-12-02) | The validation-system redesign will decide its schedule, checks and replacement policy separately. |
| Image isolation redirects `PYTHONUSERBASE` instead of disabling the user site (2026-12-01) | Fedora 42 only exposes `/usr/local` packages when user-site support is enabled. The existing Ceres SIF passed all seven smoke notebooks with a redirected empty user base and the image's Python. |
| Local blessing and publication policy (2026-12-02) | `bless` writes references from any successful environment with complete provenance; `--candidate` remains an optional preview. Only a GitHub user with write access may publish directly to upstream; fork contributors may submit reference PRs for maintainer review. No approved-environment allowlist or mandatory premerge Ceres run is used. |
| Side-effect warning and validation boundary (2026-12-02) | `bless` proceeds when Git side-effect inspection failed or its status is unknown for an older staged run, but warns automatically in the terminal, report and per-notebook reference metadata. Scheduled Ceres integration belongs to the separate validation-system redesign. |
| First local reference slice (2026-12-02) | Use one shared output extractor for `bless` and `validate`, a versioned reference, text values and loadable PNG figures. Verify one passing notebook and deliberate numeric, image and side-effect warning cases before extending to all examples. |
| Atomic reference snapshot (2026-12-02) | Build immutable cells, figures and environment provenance first; atomically switch a verified manifest only after the complete snapshot exists. An interrupted re-bless cannot mix files from two runs. |
| Dirty cofi provenance warning (2026-12-02) | Allow local blessing from editable sources, but make a dirty cofi checkout visible to reviewers in reference metadata and the report. |
| Local tolerance calibration (2026-12-02) | Three runs each of reduced-likelihood regression, xray tomography and slime mould showed exact aligned numbers in the first two, changing progress text in xray, and substantive stochastic differences in slime mould. Use `rtol=1e-6` in the reference environment and keep `1e-3` across environments; leave absolute and image thresholds provisional pending broader evidence. See `TOLERANCE_CALIBRATION.md`. |
| Tracked numeric policy and comprehensive rich outputs (2026-12-02) | Versioned `tolerances.json` holds global values for matching and differing environment fingerprints plus optional exact-path notebook overrides with a measured reason. Validation records effective values and config hash. Reference schema 2 stores all rich-output MIME types and metadata; non-PNG binary images must decode and are compared by digest, while PNGs retain RMS comparison. Existing references must be re-blessed. |
| Changed results fail by default (2026-12-02) | Broad cross-environment limits account for ordinary platform drift; results beyond them require review. `--advisory` is an explicit exploratory exit-status override for nonstructural changes. Structural changes and absent references still fail. |
| Scientific coverage pilot (revised 2026-12-02) | Output capture alone cannot establish that a notebook exposes its important result. A notebook-local assertion pilot was tested and then reverted: examples must remain unchanged for validation. Explore read-only checks of existing outputs and generated artifacts before adding any new declaration format. Do not claim full scientific coverage from a passing generic comparison. |
| Opt-outs and exclusions in tracked config (2026-12-02) | Example notebooks stay unchanged. Global normalisation of addresses, progress, paths and UUIDs, stderr as notes, hash-aligned code cells, per-cell entries only for samplers, and SIF, dirty-source and input provenance before merge. Details and checks in `STATUS.md`. |
| Measured stderr and execution policy (2026-12-04) | Uncaught cell errors, timeouts and kernel failures block blessing even if the notebook reaches later cells; ordinary stderr is output, not an execution error. Keep substantive stderr in comparison because pyGIMLi writes scientific and solver information there. Only demonstrated volatile progress and path fragments are normalised. `COMPARISON_HYGIENE.md` records the evidence and remaining artifact-coverage gap. |
| Measured presentation normalisation (2026-12-10) | Same-environment repeats showed arbitrary stream chunk boundaries, one-pixel figure bounding-box drift, generated IDs in ray-tracing progress widgets, and pyGIMLi timestamp, cache and labelled timing noise. Normalise these narrowly during comparison, retaining raw references, substantive stderr, scientific numbers, decoded figures and larger structural changes. Do not skip stochastic result cells merely to make a notebook pass. |
| One-pixel figure thumbnail rounding (2026-12-16) | Ceres rendered three FMM plots at 438x510 versus reference 437x511; Pillow produced 344x400 versus 342x400 thumbnails. Two seeded nonlinear plots also differed by one thumbnail pixel. For original dimensions drifting at most one pixel and thumbnail dimensions at most two, align the candidate thumbnail and still apply RMS; retain structural failure for larger dimension changes. Do not widen numeric or image RMS limits based on this presentation artifact. |
| Recorded package-version output (2026-12-16) | Ceres's final watermark cells printed only cofi, NumPy, SciPy and Matplotlib versions already present in the saved environment records. Across different environments, exempt such cells only when both sides exactly match their own environment documents, labels match, and code is unchanged. Preserve all other output comparisons and do not change numeric or image limits. |
| Tolerance distance and user-experience review (2026-12-14) | Show the actual numeric allowance `atol + rtol * abs(reference)` and the measured difference, plus image RMS relative to its limit. These ratios describe individual output comparisons, not scientific importance. After a representative bless-and-repeat pilot, review the terminal and report layout as step 6 of the finishing sequence. Keep full differences available while giving users an interpretable summary. |
| Separate validation presentation (2026-12-14) | A four-notebook repeat executed successfully but two comparisons failed and printed 462 terminal lines. Keep the run's execution outcome distinct from the validation outcome, give absent references a `no-ref` status, show a bounded and varied terminal preview, and retain every difference in `REPORT.md`. An advisory exit 0 never turns a `changed` status into `pass`; missing references and structural changes still fail. |
| Read-only repository status (2026-12-14) | Bare `./nbtest` and `status` show discovered notebook count, separate latest execution and comparison scope, outcomes, dates, durations, active reference pointers and known review warnings. Compute from existing state and references; do not duplicate status or call targeted runs a whole-suite pass. Hash source and staged files for saved results. Each new comparison records its completion time, duration and active reference pointer hash; it already records the tolerance config hash. Status marks missing or changed context as needing recheck. Full snapshot verification remains in `validate`; stderr warning classification and longitudinal health belong to later work. |
| PNG transparency check (2026-12-14) | Keep the existing RGB downsampling behavior so opaque references remain comparable, but preserve alpha and compare it separately from white-backed visible RGB. An alpha-only change must be reported; no universal threshold change or notebook edit is needed. Older RGB snapshots have no historical alpha evidence and may require re-blessing if their original output was transparent. |
| Image and editable-source provenance (2026-12-14) | Cache a host-computed SIF SHA-256 by path and file identity and pass it into the image; save it with the run and refuse image blessing if the selected SIF differs. Scope editable cofi Git state to the imported package and include a digest of tracked changes and nonignored untracked files in the environment ID only when dirty. Label dirty references as development. Keep local blessing available with provenance warnings where Git state is unavailable. |
| Local reference review and status JSON (2026-12-16) | Count active reference pointers separately from Git-local reference changes so local pilots are visible as awaiting review. Provide a versioned, read-only `status --json` view from the same assessment used for terminal status. Keep scheduling and Ceres policy in the separate validation system; do not publish snapshots automatically. |
| Top-level help grid (2026-12-16) | Print a readable table of the implemented commands and key options for `./nbtest --help` and `-h`, including `mode` from the shell launcher. Keep command-specific argparse help and bare `./nbtest` status behavior. |
