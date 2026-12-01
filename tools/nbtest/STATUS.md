# nbtest status

Last updated: 2026-12-01. Update this file whenever work is done or a decision is made.

## Current state

- Design updated for approved official references and Ceres validation (`DESIGN.md`). **Slice 1 (`run`, local mode)
  is committed as `b063399`; Slice 2A (state and local report) as `c8034e1`; Slice 2B.1 provenance code as
  `e202d01`. These commits are pushed to `origin/nbtest`. The Ceres image smoke run and 2B.1 provenance
  inspection are complete; the current image has a confirmed FMM library lookup failure under isolation.
  Upstream repair branches are prepared; the replacement Ceres SIF and smoke run remain.**
- Branch `nbtest`, created from `origin/main` at `d81ceb7`; pushed to `origin/nbtest` (tracking set). The maintainer's checkout lives in a
  separate git worktree on another branch and must not be switched.
- Nothing existing has been deleted or changed; old tools stay until the final cleanup step.

## Ordered plan (revised 2026-12-01)

1. **Design policy (this documentation step)** — specify approved environments for official references, local
   candidate extracts, `needs-bless` for changed results in edited cells, and the Ceres merge gate.
2. **Finish Slice 2B** — review and commit the existing provenance code with maintainer approval, then run
   `@smoke` inside the real Ceres image and inspect hashes, outcomes, side effects and Git status. Finish public
   `mode`/`env` and image wrapper work in their planned slice.
3. **Define approved environments** — add reviewed `references/policy.json` with approved environment IDs;
   record reference environment and source notebook hash. Approval is separate from mode or locally supplied
   provenance. Define the review path for a new image or alternate reproducible environment.
4. **Implement comparison** — compare numbers, figures and output structure, including edited cells. Changed
   results in edited cells and absent references are `needs-bless` for the required Ceres check. Edited cells
   whose results match can pass with their source changes reported. `validate --strict` also requires an approved
   current environment and an explicit blessing when the reference environment ID differs. Prototype on `@smoke`,
   then expand.
5. **Implement local candidates** — `bless --candidate` writes proposed extracts under ignored `candidates/`;
   ordinary local runs and comparisons remain available without changing official references.
6. **Implement official blessing** — require `ok` execution, complete matching hashes and provenance, approved
   environment ID and available side-effect inspection. Write committed-reference files for review; the command
   itself does not commit or push.
7. **Add Ceres validation** — execute changed notebooks and prerequisites at the exact PR revision in an approved
   environment; compare strictly and block `needs-bless` and failures. This job never updates references.
8. **Add manual Ceres blessing** — after maintainer approval, regenerate selected references at an exact revision
   and prepare a reviewed reference commit. Decide the transport into same-repository and forked PR branches
   before implementing this workflow; never push directly to `main`.
9. **Set merge requirements and acceptance cases** — require the Ceres check and review of reference changes.
   Exercise unapproved local candidates, edited cells with matching and changed results, missing references,
   successful official blessing and altered submitted provenance. Then implement `publish` and report details.
10. **Cleanup only after explicit approval** — remove `tools/run_notebooks/`, `tools/post_update.sh` and the old
    notebook workflow; update `tools/README.md` and the external image integration documentation. Keep
    `tools/validation/`.

**Current boundary:** step 1 updated the design. Step 2's provenance review, local checks, code commit, push and
real Ceres image `@smoke` run are complete. Public `mode`/`env` commands and the image wrapper remain for a later
2B slice. No policy file, candidate command, comparison, blessing or Ceres workflow exists yet.

## Slice 2A: persistent state and local report (APPROVED 2026-11-26)

The smallest remaining local-mode foundation. It does not add environment fingerprints, image mode,
validation, references, blessing or publishing.

**In scope**

- `tools/nbtest/state/state.json` is local, versioned state written atomically. It contains a cumulative map of
  trusted staged notebooks and one latest-run record. `tools/nbtest/REPORT.md` is generated from that state.
- The latest run has one ordered notebook list containing only path, role (`target` or `prerequisite`) and
  status (`not_run`, `ok`, `failed`, `timeout`, `skipped` or `interrupted`). Supporting details and trusted
  original/staged hashes live in the cumulative notebook record; status is not duplicated there.
- Side effects belong only to the latest run and retain repository-relative path, change kind and Git-tracked
  flag. Hashes are used only during detection. Ignored untracked files, the expected staged copy and atomic
  temporary files are omitted. Detection is best effort: missing or inaccessible Git metadata records
  `side effects unavailable` but does not prevent execution.
- `run` preflights every selected staged copy before starting a kernel. A staged copy with no state hash
  (including Slice 1 output) or a changed hash is refused with a one-time upgrade explanation; `--force`
  permits replacement. The expected hash is checked again immediately before atomic replacement; a mid-run edit
  is left unchanged and recorded as `StagedConflict`. Forced replacement is printed but not persisted.
- `report` reads state and atomically rebuilds `REPORT.md` without importing execution dependencies. The report
  shows only the latest command. Interrupted and aborted runs retain the complete plan, with unreached entries
  shown as `not_run`.
- State loading parses JSON, checks schema version 1 and the core object containers. Corrupt or unsupported
  state stops before execution and tells the user to preserve state and staged notebooks. Additive fields do not
  bump the version and unknown notebook-record fields survive a rerun; a future breaking version must ship a
  migration rather than instruct users to delete state.
- Concurrent runs are unsupported and no lock is added. Atomic files prevent corruption; last writer wins and
  any staged/state mismatch is refused on the next run.
- A `try/finally` marks an unfinished run `aborted`; no internal exception diagnostics are stored in state.

**Acceptance groups (manual; no test framework)**

1. Normal fast run writes matching hashes and a report that `./nbtest report` reproduces byte-for-byte.
2. A Slice 1 staged file and then a manually edited trusted file are refused; `--force` replaces each. An edit
   made during execution is preserved as `StagedConflict`.
3. A targeted rerun preserves other trusted hashes; Ctrl-C records `interrupted` plus remaining `not_run`.
4. Nonignored side effects are listed, tracked changes warn, and ignored `__pycache__/` is absent.
5. Failure, timeout, corrupt state and unsupported state produce the agreed state/report or safe refusal.
6. `@smoke` retains Slice 1 outcomes and produces no unexpected tracked changes.

**Gates**

1. Specification approved. (done 2026-11-26)
2. Documentation committed before code.
3. Code written but not committed.
4. Acceptance output and before/after status shown to the maintainer.
5. Maintainer reviews the diff; only then may code be committed and pushed.

**Implementation and verification (2026-11-26)**

- Added versioned atomic state, latest-run reporting, `run --force`, staged SHA-256 preflight, side-effect
  detection and the dependency-free `report` command. User instructions and generated-file locations are in
  `README.md`.
- An existing Slice 1 staged notebook was refused without state. `--force` adopted it; a later manual edit was
  refused, and a second `--force` restored a matching saved/file hash.
- A failing notebook was recorded with its cell and error; `./nbtest report` reproduced `REPORT.md` byte for
  byte. `python -S ... report` also succeeded, confirming report generation does not import execution packages.
- Ctrl-C produced exit 130 with `interrupted` for the active notebook and `not_run` for two notebooks not
  reached. A later targeted run preserved another notebook's trusted hash.
- Ephemeral Git-repository checks covered created, modified and deleted side effects, the tracked-file warning,
  staged-file exclusion, and omission of ignored `__pycache__/`. Corrupt JSON and schema version 99 were safely
  refused. Syntax parsing and `git diff --check` pass.
- Review hardening checks: a mid-run edit survived and returned `StagedConflict`; the conditional atomic writer's
  returned digest matched the file; a no-write result preserved the older original/staged provenance pair and an
  unknown future field; removing `git` from `PATH` still ran the notebook and reported side effects unavailable;
  rapid double Ctrl-C exited 130 without a traceback and retained `interrupted` plus remaining `not_run` state.
- The local `cofidev` environment currently fails the nonlinear and linear regression examples at ArviZ's
  missing `plot_trace_dist`; its installed `pygimli` also fails on the internal module `pgcore`. nbtest records
  these as notebook failures as intended.
- Full non-Fedora smoke run (macOS 26.6.2 ARM64, `cofidev` Python 3.12.12, 2026-11-26): `./nbtest run @smoke`
  completed seven notebooks in 41.4 s — four `ok` (reduced-likelihood regression, X-ray tomography, FMM
  tomography and slime-mould) and the three environment failures above. All seven staged hashes matched state;
  no side effects or unavailable side-effect checks were recorded; Git status and the tracked diff were unchanged.
- Independent local environment run (same macOS ARM64 host, `cofCon` Python 3.10.18, cofi 0.2.10, nbclient
  0.10.2, NumPy 1.26.0, SciPy 1.15.2, Matplotlib 3.10.6, ArviZ 0.22.0): X-ray tomography was `ok` in 11.3 s
  with four figures and 19 outputs. Kernel/interpreter identity and the staged hash matched, no side effects were
  reported, Git status was unchanged, and `report` reproduced byte for byte. A separate Python 3.11 environment
  was rejected with exit 2 before execution because its standard library was broken; it changed no workspace
  state. Process start-time inspection confirmed the acceptance runs left no new kernels.

**Slice 2A is complete and pushed.** A forced timeout and an integrated notebook-created side-effect run remain
optional extensions to its acceptance matrix; they do not block Slice 2B.

## Slice 2B: mode and environment provenance (STARTED 2026-11-26)

The 2B.1 provenance code is committed and pushed as `e202d01`. The revised reference approval policy remains
future work: recording an environment ID in 2B does not approve it for official blessing.

**Required Fedora/image preflight — first gate**

1. On the Fedora maintainer machine, use the real reference `.sif`; do not substitute a built or downloaded
   image. Record Fedora, Apptainer and image paths/versions.
2. Inside that image, verify `command -v git` succeeds.
3. From inside the image, run `git -C <worktree> rev-parse --git-dir`, `--git-common-dir` and `ls-files`. Verify
   both resolved Git directories are visible. A worktree's `.git` is a pointer into the main checkout, and binding
   only the worktree can otherwise make tracked side-effect warnings silently unavailable.
4. If either Git check fails, stop before implementing image execution. Decide the minimum bind set and make
   image-mode startup fail clearly or make `bless` refuse a run whose side effects were unavailable; do not accept
   silent loss of the vtem_max tracked `.npy` warning.
5. After mode provenance is implemented, rerun `./nbtest run @smoke` on Fedora in the reference image and retain
   the raw outcomes, side-effect availability, hashes and Git before/after status.

**State rule for 2B**

- `begin_run` must receive the selected mode instead of hard-coding `local`.
- The notebook record gains `mode` and `environment_id` only when `staged_written` is true, alongside the paired
  original/staged hashes. A failed, interrupted or conflicted no-write attempt must preserve all four provenance
  values from the older staged copy.
- Future `bless --candidate` accepts staged copies from any environment. Official `bless` requires complete
  provenance (original/staged hashes, mode, environment ID) and an approved environment ID; provenance-free or
  unapproved staged copies are refused. Each blessed notebook records its approved environment ID and source
  notebook hash (2026-12-01 policy; supersedes unrestricted blessing from 2026-11-26).

**First gate passed on Ceres (2026-11-26).** Host: Rocky Linux 8.10 with Apptainer 1.5.4. Image:
`/home/kitc/inlab-apptainer/inlab.sif`. Inside the image: Fedora 42 x86_64, Git 2.54.0, Python 3.13.13 and cofi
`0.2.12+19.gc0f3596`. From `/home/kitc/cofi-examples-nbtest`, Git resolved the linked gitdir and common directory
under `/home/kitc/cofi-examples/.git`; both were visible inside the image. The tracked vtem_max `.npy` probe
passed. Apptainer's default home binding therefore preserves tracked side-effect detection for the Ceres layout.

**Ceres smoke and state inspection (2026-12-01):** A diagnostic run used the real image in the isolated Ceres
`nbtest` worktree with `--cleanenv`, `PYTHONNOUSERSITE=1`, `/opt/sphinx-venv/bin/python` and a temporary
`PYTHONPATH` extension to the image-owned `/usr/local/lib64/python3.13/site-packages` and
`/usr/local/lib/python3.13/site-packages`. Six of seven `@smoke` notebooks completed; FMM tomography failed at
cell 6 with `StopIteration` in 1.9 s while `pyfm2d` searched for `libfm2d*.so`. A subsequent read-only Ceres
check found `libfm2d.cpython-313-x86_64-linux-gnu.so` in
`/usr/local/lib64/python3.13/site-packages/pyfm2d/`. The installed `fastmarching.py` searches
`site.getsitepackages()[0] / "pyfm2d"` instead of its own package directory. A subsequent Ceres probe with
`/opt/sphinx-venv/bin/python` but without the smoke run's `PYTHONNOUSERSITE=1` and `PYTHONPATH` settings showed
that this search directory and the library directory match. Repeating the probe with the exact smoke settings
showed the lookup changing to `/opt/sphinx-venv/lib64/python3.13/site-packages/pyfm2d/`, with no matching `.so`,
while Python loaded `pyfm2d` from `/usr/local/lib64/python3.13/site-packages/pyfm2d/`. The direct import raised
the same `StopIteration`. This confirms the lookup defect under isolation. The notebook's ordinary `python3`
kernelspec uses a generic `python` command, but nbtest registers a private kernelspec using its own
`sys.executable`, so this generic command did not cause the failure.

The run completed in 2m 04s with exit 1. Its state recorded mode `image`, environment ID `env-c45ce0c80b58`, and
Apptainer detection. The run ID matched `state/environment.json`; all seven staged files matched their recorded
SHA-256 hashes and their state/metadata mode and environment IDs. Side-effect inspection was available, with no
side effects recorded. Git remained clean. This verifies the 2B.1 Fedora execution and provenance path, including
failure recording; it does not make this image an approved reference environment. The image needs a self-contained
interpreter under isolation and a corrected FMM library lookup before an authoritative all-green run.

**Repair prepared (2026-12-01):** `inlab-geo/pyfm2d` branch `codex/pyfm2d-library-path` (commit `7b2bf69`)
searches the package import paths for `libfm2d`. The initial `__file__`-only fix (`f16932f`) was superseded:
scikit-build-core editable installs can place Python source and the compiled library in separate package paths.
A local macOS editable install reproduced that split; the corrected import loaded the compiled library and one
solver-option test passed. A separate wheel install also loaded its packaged library under
`PYTHONNOUSERSITE=1`. The full Fedora notebook remains untested.
`inlab-geo/inlab-apptainer` branch `codex/nbtest-reference-image` pins the corrected commit and adds an isolated
import check to `%test`. The first Ceres build from this branch reached `%test` but failed at
`ModuleNotFoundError: dateutil`; no SIF artifact was left. Listing `python-dateutil` in the venv's ordinary pip
install was insufficient, likely because pip treated a visible external copy as satisfied. Image-definition
commit `e9d3d79` now forces a venv-local installation and checks its path and parser import early in `%post`,
before the expensive PyGIMLi compilation. A temporary local venv confirmed the install and isolated import
behavior; Fedora verification is still required. Both repair branches are pushed. This session cannot
authenticate to Ceres, so no replacement SIF has been accepted. Build from the updated image definition on
Ceres, inspect the early check and final `%test`, then rerun `@smoke` in the isolated `nbtest` worktree before
approving its environment ID.

### Slice 2B.1: runtime context and provenance

**In scope**

- One runtime context per command: mode (`local` by default, `image` only when explicitly supplied), optional
  image path, complete environment document and stable short environment ID. Mode is descriptive and does not
  grant blessing authority; the later reference policy checks approved environment IDs.
- Atomically write the latest document to `tools/nbtest/state/environment.json`. It records Python, OS/kernel/
  architecture, installed distributions, cofi and cofi-examples Git provenance where available, threading/BLAS
  details and matplotlib/FreeType details. The environment ID follows `DESIGN.md` ("Environment fingerprint"):
  it excludes the cofi-examples commit/dirty flag, paths, host kernel release, mode, image path and the
  matplotlib backend of nbtest's own process.
- `begin_run` receives mode and environment ID; neither is hard-coded in state.
- A successfully written staged copy records `mode` and `environment_id` with its paired original/staged hashes
  in both state and notebook metadata. A no-write attempt preserves the older provenance quartet.
- `REPORT.md` shows the latest environment ID. `report` remains runnable without notebook-execution packages.
- Until the wrapper slice, `NBTEST_MODE=image` and `NBTEST_IMAGE_PATH=<sif>` are the private execution interface
  used only for the Ceres acceptance run; ordinary commands remain local by default.

**Out of scope for 2B.1:** remembered `.local.json`, public `mode`/`env` commands, Apptainer re-exec in the wrapper,
image hashing, validation, blessing and publishing.

**Acceptance**

1. Local run writes a reproducible environment document and matching IDs in latest-run and written-notebook state.
2. A simulated no-write result preserves older mode/environment/hash provenance and unknown future fields.
3. `report` regenerates byte for byte with site packages disabled.
4. Direct Ceres image run records `image`, the Fedora fingerprint and matching staged provenance; Git side-effect
   information remains available.
5. The environment ID stays the same after a notebook edit, an unrelated cofi-examples commit and with
   `MPLBACKEND` set in the shell, and changes when an installed package version changes.

**Implementation status (2026-12-01): reviewed and committed as `e202d01`; Ceres provenance acceptance complete**

- Added read-only environment collection and atomic `state/environment.json`: Python, OS distribution/host kernel/
  architecture, installed distribution versions and resolved VCS commits, cofi/repository Git provenance,
  deterministic thread settings, threadpoolctl runtime data, and matplotlib/FreeType/resolved-font details. Raw
  installation URLs are not retained.
- The ID excludes machine paths, mode/image path, cofi-examples Git state, host kernel release and nbtest's parent
  matplotlib backend. It includes installed versions/resolved commits, CPU architecture/runtime kernel, thread
  counts, cofi source state, matplotlib/FreeType and the resolved default font.
- Determinism variables and private `MPLCONFIGDIR` are applied and restored by a scoped kernel-layer context;
  collection does not mutate the process environment. One runtime-context object carries mode and environment ID
  through run, state and staged-metadata writes.
- Written staged notebooks carry the same mode/environment values in state and metadata. No-write simulation
  preserved the older hash/mode/environment quartet and unknown future fields.
- Local macOS ARM64 acceptance: repeated collection was stable; fresh `cofCon` processes in local mode, image-
  labelled mode and with `MPLBACKEND=agg` all produced `env-971242d366af`; a package-version change changed the
  ID. A real tutorial run reached the deliberate 120-second timeout and wrote matching provenance in all four
  locations, a matching staged hash, available side effects and a byte-reproducible report under `python -S`.
- On 2026-12-01 the focused runtime/state invariants and `git diff --check` passed, and the six code files were
  committed and pushed. Direct SSH to Ceres reached the host but this session's key was rejected; the maintainer's
  existing Ceres terminal will run the Fedora acceptance using the private `NBTEST_MODE=image`/
  `NBTEST_IMAGE_PATH` interface.
- The first Ceres attempt pulled `63ced6a` and invoked the real image, but stopped at nbtest's dependency check
  before a kernel started: `/usr/local/sbin/python3` could not import `nbclient`, `nbformat`, `ipykernel`,
  `jupyter_client` or `jupyter_core`. The Ceres `nbtest` worktree remained clean. The image also contains
  `/opt/sphinx-venv/bin/python`. A read-only check there found all five execution dependencies plus `cofi`,
  `pyfm2d` and `pygimli`. An explicit run with that interpreter still stopped before notebook execution:
  importing `nbclient` raised `ModuleNotFoundError: dateutil` through `jupyter_client`. Both attempts left the
  worktree clean and produced no Fedora environment fingerprint. A focused startup check now imports the runner
  requirements and reports missing transitive modules before execution. A direct probe showed why `pip check`
  reported no broken requirements: without `PYTHONNOUSERSITE=1`, the venv sees `dateutil` in
  `/usr/local/lib/python3.13/site-packages` along with user-site and actions-runner paths; with the isolation
  setting, those paths disappear and `dateutil` is missing. Direct execution and `sh -lc` gave the same result.
  The real image is therefore not yet self-contained for isolated nbtest execution. Do not drop the isolation
  setting merely to satisfy this acceptance gate; the image owner must supply the missing packages in its
  intended Python environment or provide another prepared image.

**Required changes to the 2B.1 draft (review 2026-11-26; completed locally 2026-11-27)**

Measured on a copy of the draft in fresh processes: the ID was stable for an unchanged environment, but a tracked
notebook edit, an unrelated commit and `MPLBACKEND=agg` in the shell each produced a different ID.

All five corrections below are present in the current uncommitted code and covered by the local acceptance above.

1. Remove from the ID: the cofi-examples commit and dirty flag, mode, `system.release` and the matplotlib
   backend. Keep them in the document.
2. Drop the NumPy build-configuration block; threadpoolctl plus the thread variables are what `DESIGN.md` asks
   for. Keep threadpoolctl's runtime CPU kernel in the ID (see open question 2).
3. Move the `os.environ` changes (determinism variables, private `MPLCONFIGDIR`) out of
   `collect_runtime_context` into kernel setup in `kernel.py`; collection should only read.
4. Pass the runtime context instead of threading `mode` and `environment_id` positionally through
   `run_notebook`, `_run`, `_write_staged`, `begin_run` and `record_result`.
5. No container check for `NBTEST_MODE=image`: mode does not grant blessing authority, and the document records
   Apptainer detection independently.

## Slice 1: `run` creates staged notebooks (DONE 2026-11-25, commit `b063399`)

The first self-contained piece of step 1. Local mode only.

**In scope**

- Target selection: `all`, a folder, notebook paths, `@smoke` (`tools/nbtest/smoke.txt`). Discovery exactly one
  folder below `examples/` and `tutorials/`, skipping `*.nbtest.ipynb`.
- `dependencies.txt`: fixed order and automatic prerequisites; add `caber_preprocessing.ipynb` to
  `examples/vtem_max/dependencies.txt`.
- Execution with `nbclient` and a private, uniquely named kernelspec using nbtest's own Python; working directory =
  the notebook's folder; per-cell timeout plus per-notebook wall-clock watchdog; thread and hash-seed settings;
  **no `MPLBACKEND`**.
- Writes `<name>.nbtest.ipynb` next to the original, atomically; adds `*.nbtest.ipynb` to `.gitignore`.
- Stamps `metadata.nbtest` in the staged notebook: start time, duration, Python (`sys.prefix`, `sys.executable`),
  status, hash of the original. (The hash of the staged file as written moves to `state.json` in slice 2.)
- Terminal status per notebook: `ok`, `failed` (cell number + error), `timeout`, `skipped (missing: <pkg>)`
  (only for modules listed in `tools/nbtest/optional_packages.txt` that are not installed); summary line; exit
  code 0 / 1 (failed or timeout) / 2 (usage or target error) / 130 (Ctrl-C). Default timeout 3 h per notebook.
- `./nbtest` wrapper as a thin shell around `python -m cofi_nbtest run`.
- Errors (decided 2026-11-25): a `dependencies.txt` entry naming a missing notebook stops with an error; paths
  outside notebooks one folder below `examples/` and `tutorials/` are refused with an error.
- **No test framework for nbtest itself** (maintainer decision 2026-11-25): no pytest suite; nbtest is checked
  through the acceptance tests below.

**Out of scope for slice 1:** modes/image, `environment.json`, `state.json`/`REPORT.md`, validate, bless, publish,
annotations, edit guards, reporting files changed by a run. Known risk: slice 1 overwrites staged copies without
checking for edits (nobody edits them yet).

**Acceptance tests**

1. `./nbtest run @smoke`: six notebooks `ok`, or `failed` with a clear error; `pygimli_ert` reports
   `skipped (missing: pygimli)`; seven staged files written.
2. Side effects: snapshot `git status --porcelain --ignored` plus a file listing before and after; the difference
   is exactly the staged files (plus `__pycache__`). No tracked file changes.
3. Every staged notebook's `metadata.nbtest` names the `inlab` venv Python (`sys.prefix`).
4. Figures: each staged notebook has as many `image/png` outputs as its code produces (checked against a run
   without nbtest).
5. Ctrl-C during a run and a forced timeout: clean stop, no half-written staged file, no leftover `ipykernel`
   processes.
6. **Oracle:** in a scratch copy of the worktree (never the worktree or the main checkout, since the old runner
   overwrites notebooks in place), run `tools/run_notebooks/run_notebooks.py` on the smoke notebooks and compare
   pass/fail per notebook with nbtest. Every disagreement must be explained.
7. Ordering and prerequisites: `./nbtest run examples/vtem_max/three_survey_lines_smt_emcee.ipynb` lists
   `three_survey_lines_latin_hypercube_sampling`, `three_survey_lines_surrogate_model_creation` and
   `caber_preprocessing` (flat list, accepted 2026-11-25) as prerequisites before the target (all `skipped (missing: …)` locally, since PyP223 and smt are not installed).
   A typo'd `dependencies.txt` entry and a path outside the scope (e.g. `index.ipynb`) each give a clear error.

**Gates** (each needs the maintainer's OK before the next):

1. This spec approved. (done)
2. Code written. (done)
3. Smoke run: raw output and before/after diff shown to the maintainer. (done)
4. Independent review by a fresh agent given the code and this spec, not the author's conclusions. (done; all
   findings fixed and re-verified, see below)
5. Maintainer reviews the diff; only then are code changes committed. (done: approved, committed and pushed)

**Limits:** image mode cannot be verified on this machine (no `.sif`); tolerances are unproven until slice 3.

**Verification results (2026-11-25, local mode, `inlab` venv, Python 3.14.10):**

- `./nbtest run @smoke`: 6 ok, `pygimli_ert` skipped (missing: pygimli), ~35 s, exit 0. Before/after snapshot:
  only staged `*.nbtest.ipynb` files and `examples/xray_tomography/__pycache__/` appear; no tracked file changes.
- Kernel Python recorded in every staged notebook = the `inlab` venv. Figure counts equal the committed
  notebooks, except `slime_mould_algorithm_demo`: its committed cell 8 holds 5 stale figures from out-of-order
  runs, while the code shows 1; nbtest's 1 is correct.
- Timeout (`--timeout 1`, `--timeout 3`), single and triple Ctrl-C (exit 130, no traceback), dead kernel: no
  leftover kernels, no temp files, existing staged copy untouched on Ctrl-C.
- Old runner as oracle (scratch copy): agrees after explaining slime_mould (seaborn was installed in the venv
  between the two runs).
- Synthetic notebooks: `import numpyy` and a missing local helper → failed; `import cofi.xyz` → failed;
  `import pygimli` (listed, not installed) → skipped; dependencies.txt typo → error, exit 2.

**Independent review (fresh agent) findings and resolution:**

1. Any unresolvable import was "skipped", exit 0 → only `optional_packages.txt` entries can be skipped (decided).
2. Acceptance test 7 had 2 prerequisites; the flat list gives 3 → test updated (flat list accepted).
3. Staged files were created 0600 → staged copy gets the original's permissions.
4. dependencies.txt typos (non-`.ipynb` lines) were ignored → every non-blank, non-comment line must name an
   existing notebook.
5. Second Ctrl-C printed a traceback; Ctrl-C between notebooks not handled → handled.
6. `staged_sha256` could not be the hash of the file itself → removed; moves to `state.json` (decided).
7. Dead-kernel log showed only noise → known noise filtered; section omitted when empty.
8. Kernel not stopping within the grace period → kernel killed, no staged copy written, reported as failed.
9. Cancellation during kernel start-up relied on exit handlers → kernel process killed directly after each
   notebook if still alive.
10. "39 vs 40 notebooks" → explained: `variational_inference` exists only on `gaussian-vi`.

**Notes for later slices:** ipykernel 7.3 prints "Kernel is running over TCP without encryption" per kernel
(now hidden in the kernel log). `examples/xray_tomography` leaves a `__pycache__/` folder (ignored by git).

## Smoke-test set

For development, use these (`tools/nbtest/smoke.txt`, target `@smoke`). Run time is not a concern.

| Notebook | Why |
| --- | --- |
| `examples/linear_regression/linear_regression.ipynb` | main case; several methods incl. emcee sampler |
| `examples/linear_regression/linear_regression_reduced_likelihood.ipynb` | deterministic, 8 figures |
| `examples/nonlinear_curve_fitting/nonlinear_curve_fitting.ipynb` | very fast; emcee |
| `examples/xray_tomography/xray_tomography.ipynb` | deterministic, image-type figures, no extra deps |
| `examples/fmm_tomography/fmm_tomography.ipynb` | compiled solver installed from git (pyfm2d) |
| `examples/metaheuristic_optimiser_tests/slime_mould_algorithm_demo.ipynb` | nbformat 4.4, no cell ids; mealpy |
| `examples/pygimli_ert/pygimli_ert.ipynb` | missing-package case locally (`skipped (missing: pygimli)`) |

Later, image mode only: the vtem_max pair `three_survey_lines_latin_hypercube_sampling` →
`three_survey_lines_surrogate_model_creation` to exercise `dependencies.txt`.

## Open questions

1. **Reference figure resolution** — 400 px downscaled vs full resolution (~40 MB more). Asked as a comment in the
   shared design doc; not answered yet.
2. **CPU kernel in the environment ID** — included for now, so the same image on a different CPU type counts as a
   different environment and gets loose tolerances. Revisit if validating one image on two CPU types gives
   identical results.

## `dependencies.txt` (agreed 2026-11-25)

Facts (checked 2026-11-25, only `examples/vtem_max/` has a `dependencies.txt`):

- `dependencies.txt` lists `three_survey_lines_latin_hypercube_sampling.ipynb`,
  `three_survey_lines_surrogate_model_creation.ipynb`, then `caber_preprocessing.ipynb`. The old runner runs
  listed notebooks first, then the rest in `os.listdir` order (arbitrary).
- Chain: latin_hypercube_sampling writes `three_survey_lines_lhs.npy` (**tracked in git**) →
  surrogate_model_creation reads it and writes `kriging_surrogate_model.pkl` (untracked, generated) →
  `three_survey_lines_smt_bayesbay`, `_smt_emcee`, `_smt_neighpy` read the `.pkl`.
- `caber_preprocessing.ipynb` writes `caber_survey.npy` (**tracked**), which `caber_inversion.ipynb` reads.

Agreed handling (also in `DESIGN.md`):

1. Order within a folder: `dependencies.txt` entries in their order, then the remaining notebooks alphabetically
   (deterministic, unlike `os.listdir`). Always sequential within a folder.
2. Selecting a single notebook in such a folder first runs the listed prerequisites (those before it, if it is
   itself listed), so `run examples/vtem_max/three_survey_lines_smt_emcee.ipynb` works on a fresh clone.
   Prerequisites appear in the report as prerequisites.
3. Execute in place (consistent with editing the staged copy in Jupyter). Snapshot the folder before and after;
   report created/modified files and warn when a tracked file was modified (e.g. the LHS `.npy`, which is random
   unless seeded).
4. `caber_preprocessing.ipynb` was added to `examples/vtem_max/dependencies.txt` in slice 1.

## Environment notes

- Maintainer machine (2026-11-25): Fedora 45, Apptainer 1.5.5. The host virtualenv `~/.virtualenvs/inlab`
  (Python 3.14) has cofi, emcee, arviz, neighpy, bayesbay, pyfm2d, mealpy, torch, seislib, cartopy, papermill,
  nbformat, nbclient, ipykernel, threadpoolctl — **not** pygimli, pyrf96, pysurf96, pyhk, PyP223, smt.
  Useful for testing local mode and the missing-package path.
- No `.sif` image is available on this machine yet; ask the user for a path before testing image mode. Do not
  download or build images unprompted.
- All 40 notebooks have `kernelspec.name == "python3"`; 15 are nbformat 4.4 without cell ids (all of vtem_max,
  `variational_inference`, `receiver_function_neighpy`, `slime_mould_algorithm_demo`, `rosenbrock_neighpy`).
- Committed notebook outputs come from mixed environments (Python 3.9–3.14) and some are unexecuted; they are
  not used as references.
