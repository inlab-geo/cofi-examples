# nbtest status

Last updated: 2026-12-16. Update this file whenever work is done or a decision is made.

## Side-by-side figure review (2026-12-16; Ceres accepted)

- Ceres pulled `38b85bc` and ran `validate --images` on saved X-ray and nonlinear staged notebooks.
  The command returned the expected validation exit 1, produced four figure pairs for each notebook,
  and printed their ignored `index.md` paths. X-ray remains changed by four image RMS exceedances;
  nonlinear remains changed by one. Git status showed no new tracked changes or modified originals.
  Visual interpretation is pending access to the two requested Ceres panel files.
- Added optional `validate --images` output under ignored `tools/nbtest/diffs/<notebook>/`. For each changed
  notebook it writes an index and one panel per paired figure: reference, staged, and amplified visible
  difference with alpha differences shown in red. Small thumbnail drift is aligned as in the comparator.
  The terminal and `REPORT.md` point to the index. Ordinary validation performs no image-review writes.
  This is a review aid; the measured RMS result and structural checks still decide validation status.
- A changed local Neighpy example produced ten panels and the expected nonzero comparison exit. A local
  visual inspection showed the panel rendered correctly. A temporary-root FMM check produced three panels
  and confirmed that the original and staged notebook hashes were unchanged. Six focused tests pass,
  including alpha-only and small-drift panel behavior. Ceres subsequently generated the review panels
  as recorded above.
- Code and focused tests were committed as `7d9610f` and pushed to `nbtest` with the design and README.
  Ceres can now use the option on its existing staged notebooks without rerunning them.

## Version-only output handling (2026-12-16; Ceres accepted)

- Ceres pulled `e599364` and repeated comparison without executing notebooks. The watermark-only
  differences disappeared: FMM fell from 11 to 10 differences, X-ray from five to four, and nonlinear
  curve fitting from two to one. Reduced likelihood still has 54 differences, including a changed
  success flag and fitted values. Overall status remains `0 pass, 4 changed` (exit 1), correctly
  preserving scientific and figure discrepancies. Git status on Ceres still shows only its uncommitted
  environment document and one linear-regression reference, with no modified original notebook.
- The Ceres text diff showed that final watermark cells report package versions already recorded in
  each environment document. A narrow local comparator change exempts a cross-environment stdout cell
  only when its unchanged source emits package-version lines matching both saved environment records
  with the same package names and order. The raw reference and staged outputs remain intact; `env --diff`
  exposes the environment changes. An absent, stale or malformed staged environment document leaves
  the ordinary text comparison active. Same-environment version changes remain differences.
- A temporary-root FMM reference check passed the version-only case and kept four negative cases as
  differences: extra scientific text, a version unsupported by the saved environment, a changed
  inversion result and a same-environment version change. Four focused unit checks passed. Existing
  local FMM, X-ray and nonlinear comparisons remain 3/3 pass. Numeric and image thresholds are unchanged.
- Code and focused tests were committed as `bee1d06` and pushed to `nbtest`; the comparison-only
  Ceres acceptance above passed. Its FMM, X-ray, nonlinear-figure and reduced-likelihood differences
  remain open for scientific and visual review. The next useful output is a visual side-by-side view
  of the flagged figures, starting with X-ray and nonlinear curve fitting.

## Ceres cross-environment comparison pilot (2026-12-16; diagnosis open)

- Ceres pulled `d261cc2` and reran comparison only against the same four staged notebooks. The
  thumbnail-size messages disappeared; nonlinear curve fitting dropped from three differences to two.
  The result remains `0 pass, 4 changed` (exit 1), as expected. FMM's three formerly structural plots
  now report RMS 22.44 or less against limit 10; six FMM numbers still exceed their limits. X-ray
  still has four image exceedances (13.15–15.93), nonlinear one (11.86), and the older reduced-likelihood
  reference 43 numeric plus six image exceedances. The Ceres worktree shows only its uncommitted
  environment document and linear-regression reference, with no modified original notebook.
- Source inspection confirms the FMM figures show ray paths and inferred/true velocity models; X-ray
  figures show inferred/true models and uncertainty; nonlinear's remaining image includes synthetic
  observations. Their RMS failures cannot be dismissed as thumbnail rounding. A read-only Ceres text
  diff confirmed that the final printed version cells differ only in package versions: Ceres reports
  cofi 0.2.12, NumPy 2.2.6, SciPy 1.17.1 and Matplotlib 3.11.2 versus the local reference's
  editable cofi 0.2.12+19.gc0f3596, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.10.8.
  These differences are already recorded in environment provenance but currently count as output
  differences. In contrast, FMM's objective sequence and inferred model values change, and the
  reduced-likelihood fitted values change with a `Success: True` versus `False` result. The latter
  reference has older, incomplete editable-cofi provenance. No tolerance or reference was changed
  based on this cross-environment result; version-only output handling and scientific comparison
  need separate decisions.
- A comparison-only check of the successful Ceres staged copies against four committed references returned
  `0 pass, 4 changed, 0 no-ref` (exit 1). It used the configured different-environment limits
  `rtol=1e-3`, `atol=1e-8` and image RMS 10. Git status still showed only the uncommitted Ceres environment
  document and newly blessed linear-regression reference; no original notebook was changed.
- FMM tomography had 11 differences: a comparison-image size change, six numeric exceedances (worst 145x)
  and other text differences. X-ray tomography had five: four PNG RMS exceedances (13.15–15.93 versus 10)
  and one text difference. Seeded nonlinear curve fitting had three: two comparison-image size changes and one
  text difference. The older reduced-likelihood reference had 54: 43 numeric exceedances (worst 464x), six
  PNG exceedances (worst 1.97x) and other differences. These are genuine `changed` statuses under the current
  policy, not execution failures.
- Ceres confirmed three FMM plots changed from 437x511 to 438x510 pixels, producing 342x400 versus
  344x400 thumbnails. Two seeded nonlinear plots had one-pixel original and thumbnail drifts. The
  comparator previously classified these thumbnails as structural despite its one-pixel original-size
  allowance. A narrow code correction aligns the candidate thumbnail for an original drift of at most
  one pixel and a thumbnail drift of at most two, then applies the existing visible RGB and alpha RMS
  checks. Its local regression check passed the observed drift, a larger structural change and a
  changed-pixel RMS failure; existing local FMM, X-ray and nonlinear references still passed 3/3.
  The correction was committed as `e05a3bd` and pushed to `nbtest` for a comparison-only Ceres retest.
  Numeric and image RMS tolerances remain unchanged. FMM numeric, X-ray pixel and reduced-likelihood
  scientific differences still need review, as do the unexplained nonnumeric text differences.

## Ceres image provenance acceptance (2026-12-16)

- The maintainer pulled `nbtest` at `94d660c` into the separate Ceres worktree and selected the existing
  rebuilt Fedora SIF. `./nbtest run @smoke` completed 7/7 notebooks in image mode with exit 0 in 1m32s,
  environment `env-a4a1e25bbc65`. Side-effect inspection was available and reported no changes.
- An independent host SHA-256 of the SIF matched the recorded container digest
  `6439dd1bf3b313a8a78a184fa358b3ead362e6db3c86ebd30026970da0993f96`. For all seven notebooks,
  the saved staged-file hashes, image mode, environment IDs and SIF digests matched state and notebook stamps.
  The audit printed `provenance audit PASS`.
- On Ceres, `linear_regression.ipynb` was blessed from the successful image run and immediately validated:
  one pass, zero differences, exit 0. The acceptance shell exited 0. Git status showed only the new,
  uncommitted Ceres environment document and reference folder; no original notebook was changed. These files
  remain in the Ceres worktree for review.
- The Ceres dashboard showed five active pointers (four tracked on `nbtest`, one new local pointer) and 39
  missing references. Its one provenance warning belongs to the previously committed reduced-likelihood
  reference, whose metadata says cofi came from a checkout with uncommitted or untracked files. It is separate
  from this image run. The Step 3 Ceres acceptance gate is complete; whole-suite comparison and reference
  coverage remain open.

## Terminal help grid (2026-12-16)

- Top-level `./nbtest --help` and `-h` now show a width-aware command grid covering status, mode, environment,
  execution, validation, blessing and reports, plus the main options and target syntax. The list includes the
  launcher's `mode` command; per-command argparse help remains unchanged. Checked at default and 70-column
  widths without loading notebook execution packages. The implementation is committed as `ec69d29`.

## Local coverage and dashboard handoff (2026-12-16)

- In the existing `cofidev` environment, `fmm_tomography.ipynb`, `xray_tomography.ipynb` and the seeded
  `nonlinear_curve_fitting.ipynb` completed cleanly, with matching source/staged hashes, 11 decoded PNG outputs
  between them, no cell errors and no detected side effects. All three were blessed locally, then each rerun
  and validated at the same-environment numeric limits; each passed with zero differences. These are
  reference candidates committed on `nbtest` as `89ab731` with full local environment provenance for maintainer
  review; they are not merged into `main`. The two known stochastic linear-regression notebooks remain changed;
  no blanket tolerance was widened. This expands active pointers in the checkout to seven of 44 notebooks:
  four tracked on this branch, and three other linear-regression pointers plus a modified reduced-likelihood
  pointer still local and uncommitted.
- The UX review found that active local pointers looked fully blessed despite uncommitted files. `status` now
  separately counts Git-local reference changes and lists affected notebooks as awaiting review. In this
  checkout it reports seven active pointers, four with local changes and 37 missing; the latest targeted runs
  passed, but whole-suite health remains unavailable. Git inspection is explicitly
  unknown in a ZIP checkout or when Git cannot inspect the repository.
- `status --json` provides a schema-1, read-only machine handoff from the same assessment as the terminal
  dashboard: checkout commit, generated time, latest run and comparison counts, reference coverage, per-notebook
  outcomes and review reasons. It can be captured by the separate validation system later. No files or workflow
  in that repository were changed. The Ceres image acceptance subsequently passed as recorded above.
- A comparison-only pass across all seven locally active pointers returned five matches and two changed
  stochastic linear-regression notebooks (Neighpy: 81 differences; sea level: 368). It took about one second,
  displayed a bounded preview, kept full differences in `REPORT.md`, and returned exit 1 as expected. The
  dashboard now shows one notebook in the latest execution, seven in the latest comparison, seven current
  saved outputs and no whole-suite verdict. No notebook was rerun or reference changed by this comparison.

## Current handoff (2026-12-16)

- Comparison hygiene, blocking cell-error handling, read-only status, terminal summaries and provenance
  changes are committed as `7d38519`. The design clarification is committed as `30f305f`. Local syntax,
  compilation, comparison-only linear-regression and focused provenance checks passed.
- The four linear-regression reference pointers and snapshots in this worktree are experimental and remain
  uncommitted. Two repeated stochastic notebooks still differ; they need notebook-specific scientific checks
  before their reference changes are accepted. No original notebook was edited by this work.
- The Step 3 image-mode run and bless gate subsequently passed in the separate Ceres `nbtest` worktree using
  the existing Fedora SIF. Review reference coverage and the downstream validation dashboard handoff separately.
- Earlier dated sections below record findings at the time; references to code being uncommitted are historical.

## Step 3 provenance implementation (2026-12-14; local acceptance)

- The existing input fingerprint was audited: it ignores notebook bytes, changes when a visible data file changes,
  and the four linear-regression run records match their local reference metadata. It remains a pre-run folder
  fingerprint, not a check of generated artifact contents or ignored/downloaded inputs.
- The host image helper now hashes a selected SIF and caches the result in ignored `.local.json` by resolved
  path, size, nanosecond modification/change times, inode and device. The wrapper forwards the digest to the
  image. Run environment, state and staged metadata retain it; image blessing refuses changed bytes or older
  image runs without a recorded hash. The SIF hash remains outside the environment ID. Fake-image cache,
  wrapper forwarding, stable-ID and blessing refusal/acceptance checks passed. The real Ceres SIF run and bless
  subsequently passed on 2026-12-16; no image was built or changed here.
- Editable cofi provenance now scopes Git inspection to the imported package directory. It records the current
  commit, up to 20 changed paths, their total count and a digest of the tracked diff plus nonignored untracked
  file contents. The digest enters the environment ID only when dirty. A temporary Git-repo check confirmed
  unrelated notes do not mark the package dirty, while source edits and untracked content changes change the
  digest. Dirty blessings are labelled development references and refuse an old dirty environment document
  without a digest. The current clean `cofidev` keeps its prior environment ID `env-c734cd3312b6`.
- A comparison-only linear-regression check remained two pass and two known stochastic changes, with no
  notebook source or reference rewrite. The code was subsequently committed as `7d38519`.

## Step 1 comparison and cell-error review (2026-12-14)

- The existing `force_raise_errors=True` runner behavior passed a real scratch
  kernel test: an uncaught error in a `raises-exception` tagged cell stopped
  execution, left later cells untouched and made the staged copy unblessable.
  A forged `ok` stamp with an `error` output was also rejected. The focused
  normalisation controls retained scientific numbers, progress counts, code-cell
  additions and stdout/stderr distinctions while removing measured presentation
  noise.
- Review found and fixed an alpha-only PNG false pass. Image extraction now
  retains transparency without changing the RGB resize path used by existing
  references. Comparison checks displayed RGB plus alpha. An initial RGBA resize
  approach caused three false image differences in reduced-likelihood regression;
  it was replaced, and comparison-only validation returned to two passes and two
  known stochastic changes. All 33 current linear-regression staged PNGs are
  opaque. The image change was subsequently committed as part of `7d38519`.
- Step 1's local behavior is verified; the code was committed as part of `7d38519`.
  Historical transparent RGB snapshots outside the measured pilot may need
  re-blessing. Further warning-path masking and generated-file content checks
  remain evidence-dependent work, not generic exclusions.

## Read-only repository status (2026-12-14)

- Added `./nbtest status` and bare `./nbtest` as an immediate health view. It discovers notebooks in scope,
  counts latest-run execution and comparison outcomes separately, counts active/missing/stale/invalid reference
  pointers, and lists notebooks with known issues. It runs on host Python even if image mode is selected and
  writes no state or report. Whole-suite results require both saved scopes to cover every discovered notebook.
- On this worktree's four-notebook linear-regression pilot the view reports 44 discovered, four completed in
  the latest targeted run, two matching and two changed comparisons, four active local reference pointers and
  40 without references. Its whole-suite verdict is unavailable. The four reference pointers remain local
  experimental results; the two changed stochastic examples need scientific checks before blessing again.
- “Known review warnings” counts notebooks with recorded reference provenance warnings, tracked side effects
  or unavailable side-effect inspection. It does not classify notebook stderr. Status checks reference pointers,
  source hashes and snapshot folder presence; `validate` remains responsible for full snapshot integrity and
  output comparison. Longitudinal status and Ceres scheduling remain in the separate validation-system work.
- Saved outputs are now checked against their source and staged file hashes. New validation results record the
  active reference pointer hash; status flags comparisons after that pointer or `tolerances.json` changes, or
  when an older comparison lacks a recorded pointer hash. A comparison-only `validate` refreshed the existing
  four-notebook pilot without rerunning kernels: two pass, two remain changed, and all four saved outputs and
  comparison contexts are current. Synthetic checks confirmed that staged edits, source edits, pointer changes
  and tolerance changes are shown as stale or needing recheck.
- The latest comparison now records its own UTC completion time and duration in state and `REPORT.md`, separate
  from the earlier execution. The read-only four-notebook comparison took about one second; the previous run
  took 12m39s. These distinct times appear in `./nbtest status`.

## Linear-regression reference and layout pilot (2026-12-14)

- `cofidev` ran all four original notebooks in `examples/linear_regression` successfully
  (12m59s total); staged and original hashes, execution stamps and environment IDs
  matched. Side-effect inspection was available and reported no file changes. The
  first sandboxed attempt failed to create Jupyter kernel sockets, so the successful
  run used the authorised unsandboxed execution environment.
- All four were blessed **locally for this stability experiment** with environment
  `env-c734cd3312b6` and a 21-file pre-run input fingerprint. The existing
  reduced-likelihood pointer was replaced locally; its earlier Git version remains
  recoverable. No reference was committed or pushed, and no original notebook was
  edited. Reduced-likelihood's Newton-CG output still says `Success: False`; its
  repeatability does not resolve the earlier scientific concern.
- `./nbtest validate --run examples/linear_regression` executed all four again in
  12m39s, then returned exit 1. Standard linear regression and reduced-likelihood
  passed against their new local references. Neighpy changed in 81 reported places,
  including 36 numeric and nine image comparisons plus structural differences.
  Sea-level changed in 368 reported places, including 304 numeric and two image
  comparisons plus structural differences. These notebooks contain stochastic
  sampling; do not widen global tolerances or bless the repeat merely to clear
  their status. Define external scientific invariants for their results first.
- The comparator now prints each finite numeric difference against its allowed
  absolute difference and their ratio; images show RMS versus limit, ratio and
  excess. The notebook summary reports counts and worst ratios. The old
  reduced-likelihood reference provided a real cross-environment check: 43 numeric
  exceedances (worst 464x allowance) and two images (worst 1.85x RMS limit).
- **Step 6, layout review and correction:** the first four-notebook validation
  printed 462 terminal lines and reported only execution exit 0 in `REPORT.md`
  despite validation returning 1. The revised terminal gives each notebook's
  status, tolerance summary and up to six varied preview differences, then a
  final `2 pass, 2 changed, 0 no-ref (exit 1)` line. `REPORT.md` retains all 449
  differences and now names separate execution and validation targets, summaries
  and exit codes. A missing reference is `no-ref`, not `changed`. The worst-factor
  ratio remains a measured output-token exceedance, not a scientific quality
  score; near-zero references and repeated printed values can make it large.
  The local layout meets this pilot's at-a-glance criteria, while visual image
  diffs and scientific interpretation of stochastic outputs remain future work.
- Read-only validation checks passed without rerunning kernels: one matching
  notebook returned 0; an unreferenced staged notebook returned `no-ref` and 1
  even with `--advisory`; Neighpy's structural change returned 1 with
  `--advisory`; a temporary copy of the older reduced-likelihood reference
  returned `changed` with exit 1 normally and exit 0 under `--advisory` while
  retaining all 51 differences. `./nbtest report` rebuilt the four-notebook
  report with execution exit 0 and validation exit 1. The source notebooks and
  active references were not changed by these checks.

## Finishing sequence (revised 2026-12-16)

1. Comparison hygiene and blocking cell-error handling are implemented and locally checked.
2. Terminal execution, comparison and tolerance-distance results are implemented and locally checked.
3. Image, dirty-source and input provenance are implemented and checked locally; the Ceres image gate passed.
4. Build reviewed reference coverage, using the four-notebook pilot to identify
   stochastic cases that need specific scientific checks.
5. The versioned, read-only status JSON handoff is implemented locally. Integrating it into the separate
   validation dashboard remains for that system's redesign.
6. The terminal and report layout was reviewed with a two-notebook repeat; local reference changes now appear
   as review work. Revisit with wider reference coverage.

## Updated `cofidev` execution audit (2026-12-07 to 2026-12-09)

- The updated local `cofidev` has all modules in `optional_packages.txt`, including
  `pygimli` and `pyfm2d`. Its nbtest environment ID is `env-c734cd3312b6`.
  `./nbtest run @smoke` passed seven of seven notebooks in about 1m40s.
- A wider diagnostic execution passed **43 distinct notebooks out of 44**. The
  passes were collected across interrupted batches, not one complete `run all`.
  No notebook produced an ordinary execution failure. The surface-wave example
  requests 12 chains of 350,000 iterations: it timed out once under a 30-minute
  limit, then passed in 57m54s with a one-hour limit. The surface-wave tutorial
  passed in 12m11s in its checked-in fast mode. Both had no reported side effects
  and their kernels and child workers exited. The remaining Neptune Bayesian
  notebook enables 10,000 and 50,000 MCMC steps; its checked-in output reports
  nearly two hours of sampling. Its isolated run was stopped cleanly after
  141 minutes at the maintainer's direction because reporting every long
  notebook is unnecessary for constructing validation. It remains unverified,
  not failed. nbtest recorded exit 130 and shut down the kernel.
- For the initial 43 successful staged copies, saved hashes, source hashes,
  execution stamps, and environment IDs matched their run records. All 1,217
  code cells and 15,859 output records parsed; 277 PNG figures decoded. After
  the slime-mould repeat and stream normalization, the current 43 staged copies
  have 15,861 raw records reduced to 1,049 comparison records. This verifies
  capture and file integrity, not scientific correctness.
- The freshly executed surface-wave tutorial exposed 41 widget-view JSON outputs
  absent from its checked-in copy. All are `Ray tracing` progress displays at
  0/130. Their generated 32-hex `model_id` values are ignored only when both
  sides are recognized progress widgets; widget version and progress count
  remain checked. A deliberate version, count or non-progress widget change
  remains visible. Raw reference data remains unchanged; notebook-level widget
  state is not compared.
- A repeat of the seeded slime-mould notebook still changed numerical values
  and figures beyond the global tolerances. One cell's logical stdout
  was arbitrarily split into four versus six records; comparison now joins
  adjacent ordinary stream chunks on the same channel. A narrow check confirmed
  the false structural difference disappears while the substantive variation
  remains. Three figure widths also differed by one original pixel while their
  resized comparison dimensions matched. That one-pixel bounding-box drift is
  now ignored, with pixel RMS still checked; all three figures still exceed the
  RMS limit. After the presentation fixes, the repeat has no structural
  difference but still has 36 text differences at cross-environment `rtol=1e-3`
  and three figures above the RMS limit. No per-cell opt-out has been added:
  the variable cells hold most of the algorithm's scientific result, so a
  narrow external invariant should be defined first.
- A same-environment pyGIMLi ERT repeat exposed timestamp, cache and labelled
  timing noise plus one reordered diagnostic line. Narrow comparison-time
  normalisation removes those presentation differences while preserving the
  scientific data-error estimate, mesh counts and travel times. The repeat
  then had zero text or structural differences and six pixel-identical figures.
  Absolute cofi source warning paths in other notebooks still need a measured
  cross-environment comparison before any further path masking.
- Comparison-hygiene code in `references.py`, the blocking-error setting in
  `runner.py`, and an input fingerprint implementation remain uncommitted for
  maintainer review. The 2026-12-14 pilot above created local, uncommitted
  references. Stochastic cell exceptions need an external scientific invariant
  first. Reduced-likelihood's changed Newton-CG success flag needs scientific
  review before its new local reference can be accepted.
- Two `vtem_max` notebooks wrote files during execution: one changed the tracked
  `three_survey_lines_lhs.npy`, and one created `kriging_surrogate_model.pkl`.
  Copies and SHA-256 evidence are retained in ignored
  `state/full_suite_20261207/`; the tracked file was restored and the generated
  untracked file removed after the run. Four of the six saved arrays in the
  regenerated `.npy` differ numerically from the tracked file. Staged outputs
  from the downstream VTEM notebooks therefore depend on generated inputs. The
  new pre-run fingerprint detects the different `.npy` bytes for downstream
  runs, but does not compare the generator's output file with a reference.
  Review these artifacts before blessing.
- Input provenance pilot (2026-12-10): the existing pre-run folder snapshot now
  yields a deterministic SHA-256 over sorted non-notebook paths and file hashes,
  plus a file count. The staged record retains this fingerprint with its staged
  hash; `bless` copies it into reference metadata. If a later output comparison
  differs, `validate` includes a note when both input fingerprints exist and
  differ. A focused check confirmed that replacing the VTEM `.npy` digest with
  the archived generated digest changes the fingerprint. One real local run of
  `nonlinear_curve_fitting.ipynb` passed with exit 0, and its saved one-file
  fingerprint matched a fresh folder snapshot. Older references without this
  field still compare. This is provenance evidence, not validation of generated
  artifact contents; it does not cover ignored files, downloads, or files
  outside the notebook folder. Git snapshot failure leaves the fingerprint
  unknown and retains the existing side-effect warning. A scratch copy of the
  real staged notebook also passed `bless` and `compare`: identical outputs
  passed after only the input hash changed; deliberate output drift reported
  both a comparison difference and the changed-input note. The repository's
  active reference was untouched.
- A read-only generated-file pilot inspected `caber_survey.npy` and the tracked
  versus archived regenerated `three_survey_lines_lhs.npy`. The Caber file still
  matches both earlier runs byte for byte, but contains two object arrays as
  well as one finite numeric array. The VTEM files have the same six array
  shapes and dtypes but four arrays differ substantially. A universal byte or
  numeric rule would misclassify this stochastic generator. The next artifact
  step is to define specific scientific invariants and decide which files
  warrant an external comparison rule; details are in `COMPARISON_HYGIENE.md`.
- The only previously committed reference, reduced-likelihood linear regression, differs
  from this updated `cofidev` run: 43 numeric, two image-RMS, and six text or
  layout differences under cross-environment tolerances. Its reference was
  created from a different, dirty editable cofi checkout. No automatic
  re-blessing has been performed. One text difference is substantive: the
  notebook's `kernel_full` Newton-CG case prints `Success: True` in the
  reference and `Success: False` in the updated environment, with changed
  estimates. The printed package versions also changed (NumPy 2.4.2 to 2.5.5,
  SciPy 1.17.0 to 1.18.1). This requires scientific review even though the
  notebook executed without an exception. The run evidence is saved in ignored
  `state/full_suite_20261207/`; notebook sources were not edited.
- Three saved runs from the older environment printed `Success: True` for
  `kernel_full`. Two updated-environment runs printed `Success: False` with
  identical outputs at `rtol=1e-6`, `atol=1e-12` and identical pixels in all
  eight figures. The actual `./nbtest validate` command returned exit 1 against
  the old reference; its ignored report is archived in `state/full_suite_20261207/`.

## Current state

- Design updated for local blessing and reference review, with scheduled validation deferred to its separate
  system (`DESIGN.md`). **Slice 1 (`run`, local mode)
  is committed as `b063399`; Slice 2A (state and local report) as `c8034e1`; Slice 2B.1 provenance code as
  `e202d01`; public mode and environment commands as `9b001f3`. The first atomic reference and validation
  implementation is committed locally as `4a07463`. Earlier implementation commits through `9b001f3` are
  pushed to `origin/nbtest`.
  Slice 2B passed Ceres acceptance through the public wrapper in both the existing and rebuilt Fedora SIFs:
  seven of seven smoke notebooks, trusted staged hashes and clean Git status in each.**
- Branch `nbtest`, created from `origin/main` at `d81ceb7`; pushed to `origin/nbtest` (tracking set). The maintainer's checkout lives in a
  separate git worktree on another branch and must not be switched.
- Nothing existing has been deleted or changed; old tools stay until the final cleanup step.
- The first local `bless`/`validate` slice works on
  `examples/linear_regression/linear_regression_reduced_likelihood.ipynb` in `cofidev`: two executions succeeded,
  a blessed reference was written, and the second execution validated against it. Temporary-copy acceptance
  detected a changed number and corrupt image, confirmed unavailable/unknown side-effect warnings, and verified
  cross-environment values, structural failures and source-edit notes. Blessing now writes a complete
  immutable snapshot and atomically switches `reference.json`; a simulated interruption kept the prior reference
  valid, a completed switch validated, and snapshot corruption was rejected. The reference review found an
  editable cofi source marked dirty by an unrelated untracked Markdown file, so blessing now records a prominent
  provenance warning. The notebook's `cofi.__version__` output is `0.2.12`, while distribution metadata reports
  `0.2.10+45.gc5d2949`; both facts are visible in the notebook/reference provenance and need reconciliation
  before treating this development baseline as an official scientific reference.
- Step 1 review is complete: a fresh `cofidev` run validated against the committed local reference; deliberate
  number, image, structure, source-edit, side-effect and interruption cases were checked. Its commit has not been
  pushed.
- Local tolerance calibration completed nine successful executions across three notebooks in `cofidev`.
  All runs reported the same `env-5ed8928acfff` environment ID.
  Reduced-likelihood regression had 1,094 aligned numeric pairs and 16 figure pairs with no differences.
  Xray tomography had 116 aligned numeric pairs and eight figure pairs with no differences, but 16 varying
  tqdm progress outputs. Slime mould had 45/92 numeric failures at `rtol=1e-6`, 30/92 at `rtol=1e-3`, image
  RMS up to 20.57 and output-structure changes. See `TOLERANCE_CALIBRATION.md`; raw copies and analysis are
  ignored under `state/tolerance_calibration_20261202/`.
- The comparison slice now has a tracked, versioned numeric policy: matching reference fingerprints use
  `rtol=1e-6`, `atol=1e-12`; different fingerprints use `rtol=1e-3`, `atol=1e-8`. Exact notebook paths may
  override either case with a documented measurement. Validation reports the chosen values and policy hash.
  Rich-output MIME bundles and output metadata are included in schema-2 references, and non-PNG binary images
  must decode before a reference is accepted. The reduced-likelihood notebook was rerun and re-blessed in
  `cofidev`, then validated successfully. Temporary-copy checks confirmed rich-output capture, invalid JPEG
  rejection, override validation, default cross-environment exit 1, explicit advisory exit 0, and structural
  exit 1 even with advisory. The older schema-1 snapshot is retained in Git history and the reference folder.
- Scientific coverage remains a separate concern: the earlier 39-notebook audit found 545 saved output records,
  but four had none; before the 2026-12-14 local pilot only one notebook had a committed reference. Output comparison does not inspect every
  in-memory result or the contents of generated files. A notebook-local assertion/metric pilot passed two local
  runs, but was reverted at the maintainer's request: validation must not alter example notebooks. The next
  coverage pilot should read an existing file-producing `vtem_max` notebook's artifacts outside the notebook.
  No second config file was needed for the reverted pilot.
- Before merge, verify the planned image SHA-256 is present in blessing provenance; current environment capture
  records the SIF path but does not hash its contents. Editable cofi provenance records the checkout commit and
  dirty flag, not a digest of dirty source contents. Input data file contents are not individually fingerprinted.

## Review findings before pushing (2026-12-02, reviewer; not yet decisions)

`origin/main` was merged into `nbtest` (`9505a2b`; clean). `main` brought five notebooks (four new tutorials and a
variational-inference extension), so discovery now finds 44, not 39; the new tutorials have not been run under
nbtest. The audit below uses stored outputs of the 44 checked-in notebooks and the committed comparator.

1. **Volatile output text fails every run, even in the reference environment.** 26 of 44 notebooks store an
   object address (`<matplotlib.legend.Legend at 0x7f6c5bef0200>`, 10 notebooks), a progress bar or a home or
   site-packages path in text output. Checked with `_text_differences`: two different addresses, tqdm rates and
   home paths each report "nonnumeric text or numeric layout changed". Looser cross-environment numeric limits
   cannot help. The planned exclusions are therefore needed for the primary "Bob" case, not only a few notebooks.
2. **stderr is compared as text.** The first design listed stderr as not compared (warnings new/gone). Today a
   `stderr` stream is compared like stdout and a warning that appears or disappears changes the output count
   (structural, so `--advisory` cannot waive it). 20 of 44 notebooks store stderr output; package versions change
   warning text and paths.
3. **Position uses all cells.** `position` is the index among all cells, so one inserted or removed markdown
   cell shifts every later code cell and reports a structural "cell position changed" with identical code
   (reproduced on `linear_regression_reduced_likelihood`: 26 of 26 code cells shift). A prose-only edit would
   force a re-bless and `--advisory` does not waive it. Compare by code-cell ordinal or source hash.
4. **Opt-outs conflict with "examples stay unchanged".** `nbtest-skip` is a tag inside the notebook, and the
   documented fix for non-deterministic notebooks is a seed. Slime mould fails 45/92 numbers at `rtol=1e-6`
   in one environment. Replace the tag with config keyed by notebook path and cell (code-cell ordinal plus source
   hash), beside `tolerances.json`; global rules for volatile text; per-notebook entries only for samplers.
5. **`publish` would write into originals** (copy and metadata stamp). If kept, make it an explicit maintainer
   action and drop the stamp; the reference already records the environment ID.
6. **Source hashes.** `reference.json` `source_sha256` is written but never read by `validate`, and the per-cell
   hash only produces an informational "code source changed" note. Not needed for pass or fail. The run-time
   `original_sha256` check before `bless` and `publish` is the one that matters (it ties a reference to the file
   that was executed). Hashes become useful again as a stable cell key for config opt-outs (item 4).
7. **Housekeeping.** `snapshots/ec7be0d6…` is now unreferenced (schema 1); an untracked `bb400d9b…` snapshot is
   also unreferenced. Both can be pruned after review. The `Scope` count in `DESIGN.md` is updated.

### Remediation plan (direction agreed 2026-12-02; no code until the maintainer says build)

Comparison hygiene started on 2026-12-04 at the maintainer's request. See
`COMPARISON_HYGIENE.md` for the 44-notebook output inventory, repeat-run results,
negative controls and coverage limits. The local implementation anchors code
cells by source hash, pairs edits within gaps, and handles measured progress and
presentation identifiers, rich text and
duplicate figure/Markdown reprs. The earlier proposal to omit all stderr is withdrawn:
pyGIMLi stderr includes data-error estimates and solver information. Substantive stderr
remains compared. The sea-level notebook failed in the earlier `cofidev` because
its ArviZ lacked `plot_trace_dist`; it passed after the environment update. The
file-producing caber notebook succeeded twice with identical `.npy` bytes, but artifact
contents are not yet covered by `validate`. Config opt-outs, provenance tightening and
annotations remain future steps.

Decision: opt-outs, exclusions and numeric exceptions live in tracked config, never in notebooks (no tags,
assertions, seeds or stamps). Rules apply when comparing, not when blessing (references keep the raw text), so
adding a rule needs no re-bless. Verified addition to item 1 above: xarray/ArviZ HTML outputs carry random UUID
ids (`section-d426bae9-…`) in 8 outputs across 6 notebooks, and schema-2 compares `text/html` by equality, so
they differ on every run.

1. **Comparison hygiene (no schema change).** Normalise both sides before tokenising: `at 0x…>` addresses;
   tqdm/progress lines (keep percent and n/total, mask the elapsed and rate bracket); absolute home, temp and
   site-packages path tokens; UUIDs. Never exclude by unit. Compare `text/html` and `text/markdown` with the
   tolerant text comparison after UUID masking. Leave `stderr` out of value and output-count comparison and
   list new, gone and changed warnings in the report as notes (the original design). Align code cells by source
   hash (`SequenceMatcher`; edited cells pair by position within a gap), report added or removed code cells as
   structural, and drop the all-cell `position` check so markdown-only edits pass. Print the rule-set hash
   beside the tolerance hash. Check: two addresses, tqdm rates and home paths compare equal; a markdown cell
   inserted in a temporary copy passes; a deleted code cell and a changed number still fail.
2. **Config opt-outs.** Extend `tolerances.json` notebook entries with `cells`: `{code_cell, source_sha256,
   compare: "skip" | {rtol, atol}}`, reason required. A rule whose hash no longer matches is reported as stale
   instead of silently applying. Use for genuine samplers only (slime mould first). Remove `nbtest-skip` from
   `extract()`. Check: the entry makes a sampler pass against itself; deleting it fails; editing the cell makes
   it stale.
3. **Provenance (maintainer-requested merge gate).**
   - Image: hash the SIF at `run` time in the host helper, cached in `.local.json` by path, size and mtime;
     pass `NBTEST_IMAGE_SHA256`; record `container.sif_sha256`; keep it out of the environment ID (package
     content is already in the ID); `bless` refuses if the hash differs from the run's. This tightens the
     earlier "hash at bless time only" so the file cannot change between run and bless (about 5 GB; hashed
     once per image change).
   - Dirty cofi: scope `git status` and `git diff` to the imported package directory, record `dirty_files`
     (capped) and a `dirty_digest` (`git diff HEAD --binary` plus untracked file digests); the digest joins the
     ID only when dirty. An unrelated untracked file (the Markdown file that currently marks the reference
     dirty) no longer counts. Dirty references are labelled development references; official ones come from a
     clean cofi at a pushed commit (review rule).
   - Inputs: persist from the existing pre-run `snapshot_folder` an `inputs_sha256` (sorted path and digest of
     the notebook's folder, excluding notebooks) and file count in `reference.json`; `validate` says "input
     files changed since bless" when results differ. It does not cover runtime downloads or files outside the
     folder.
4. **Annotations and `diffs/`** in staged copies only (the design's validate output), then dashboard export.
5. **Bless the corpus** after 1–3, with a repeat-run stability report to suggest step 2 entries.
6. **`publish` stays deferred**; if built, an explicit maintainer action with no metadata stamp.

## Ordered plan (revised 2026-12-02)

1. **Design policy (revised 2026-12-02)** — anyone may bless locally with complete provenance. GitHub write
   access governs direct upstream publication. Scheduled validation is outside nbtest's implementation scope.
2. **Finish Slice 2B (done 2026-12-01)** — public `mode`/`env` and the image wrapper use the image's Python
   and a redirected private user base; Ceres acceptance passed in both SIFs.
3. **Define reference provenance and review (done 2026-12-02)** — record the blessing environment ID,
   complete environment document and source notebook hash. There is no approved-environment allowlist.
   Review notebook, results and provenance before merging references.
4. **Implement comparison (first local slice working)** — compare numbers, figures and output structure, including edited cells. Report
   changed or absent references for local blessing and review. Use tight tolerances for a matching environment
   ID and broader tolerances otherwise; changed results fail by default in both cases. `--strict` selects tight
   limits in any environment, and `--advisory` explicitly permits nonstructural changed results.
   Prototype on `@smoke`, then expand.
   Pilot read-only scientific checks of existing outputs or generated artifacts before claiming broader result
   coverage; example notebook sources must remain unchanged for validation.
5. **Implement optional local candidates** — `bless --candidate` writes previews under ignored `candidates/`;
   it is not required before ordinary local blessing.
6. **Implement blessing in any environment (first local slice working)** — require `ok` execution, matching hashes and complete provenance;
   record the environment ID and notebook source hash. Automatically warn in terminal output, `REPORT.md` and
   committed per-notebook reference metadata when side-effect inspection failed or is unknown for an older
   staged run. Write reviewable reference files; the command itself never commits or pushes.
7. **Set publication review and acceptance cases** — only GitHub users with write access publish directly to
   upstream; fork contributors may submit reference PRs for maintainer review. Exercise local blessing, changed
   cells, missing references, incomplete provenance, unavailable or unknown side effects and cross-environment
   comparison reports.
   Then implement `publish` and report details.
8. **Cleanup only after explicit approval** — remove `tools/run_notebooks/`, `tools/post_update.sh` and the old
    notebook workflow; update `tools/README.md` and the external image integration documentation. Keep
    `tools/validation/`.

**Current boundary:** steps 1–3 are specified, Slice 2B is implemented, and a first `bless`/`validate` cycle
works for one local notebook. Comparison still needs the planned automatic exclusions, output annotations,
broader acceptance and tolerance calibration. Optional candidates and `publish` do not exist yet. Existing
scheduled validation does not compare nbtest references; any integration belongs to the validation system.
The same-environment relative tolerance is now `1e-6`; cross-environment remains `1e-3`. The existing absolute
tolerances (`1e-12` and `1e-8`) remain provisional: the sampled near-zero values did not drift, and these runs
did not cross OS or CPU types. Progress-output handling and stochastic examples remain comparison work.
The calibration report is committed as `6037bc0` and the comparator change as `764c2c6`; neither has been pushed.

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

The 2B.1 provenance code is committed and pushed as `e202d01`. An environment ID records origin but is not
an approval token. Blessing is allowed in any environment with complete provenance; publication requires review.

**Required Fedora/image preflight — first gate**

1. On the Fedora maintainer machine, use the real reference `.sif`; do not substitute a built or downloaded
   image. Record Fedora, Apptainer and image paths/versions.
2. Inside that image, verify `command -v git` succeeds.
3. From inside the image, run `git -C <worktree> rev-parse --git-dir`, `--git-common-dir` and `ls-files`. Verify
   both resolved Git directories are visible. A worktree's `.git` is a pointer into the main checkout, and binding
   only the worktree can otherwise make tracked side-effect warnings silently unavailable.
4. If either Git check fails, stop before implementing image execution and decide the minimum bind set. A run
   may proceed without side-effect inspection, but `bless` must warn in the terminal, report and committed
   per-notebook reference metadata; do not silently lose the vtem_max tracked `.npy` warning.
5. After mode provenance is implemented, rerun `./nbtest run @smoke` on Fedora in the reference image and retain
   the raw outcomes, side-effect availability, hashes and Git before/after status.

**State rule for 2B**

- `begin_run` must receive the selected mode instead of hard-coding `local`.
- The notebook record gains `mode` and `environment_id` only when `staged_written` is true, alongside the paired
  original/staged hashes. A failed, interrupted or conflicted no-write attempt must preserve all four provenance
  values from the older staged copy.
- Future `bless --candidate` is an optional local preview. `bless` accepts staged copies from any environment
  when execution succeeded and provenance is complete (original/staged hashes, mode, environment ID and the
  environment document). Each blessed notebook records its environment ID and source notebook hash. If
  side-effect inspection failed or the staged notebook is from an older run with unknown inspection status,
  blessing succeeds with a prominent review warning.

**Ceres image preflight (2026-11-26):** Host Rocky Linux 8.10, Apptainer 1.5.4; image
`/home/kitc/inlab-apptainer/inlab.sif` contains Fedora 42 x86_64, Git 2.54.0 and Python 3.13.13.
The linked worktree's gitdir and common directory are visible inside the image, and Git recognizes the tracked
vtem_max `.npy` file. The default home bind supports tracked side-effect inspection in this layout.

**Fedora isolation finding (2026-12-01):** Fedora's Python adds image-owned `/usr/local` packages only when
user-site support is enabled. `PYTHONNOUSERSITE=1` hid those packages. A diagnostic run using the Sphinx venv
and a manual `PYTHONPATH` extension finished 6/7 smoke notebooks; FMM failed because the old pyfm2d loader
looked for its library under the venv. That diagnostic environment (`env-c45ce0c80b58`) is unsuitable for
scientific references, although its staged hashes, mode and environment provenance were consistent.

With `apptainer exec --cleanenv`, `PYTHONUSERBASE=/nonexistent`, the image's `python3`, private IPython/Jupyter
configuration directories and no manual `PYTHONPATH`, all seven smoke notebooks passed in 1m 32s
(`env-aa89cbd95bfa`). Imports resolved `cofi` and `pyfm2d` under image-owned `/usr/local` and pygimli
under `/opt/gimli`; the host user site was absent from `sys.path`. The Sphinx venv also imports cofi,
pyfm2d and dateutil under this setting. No official reference has been blessed.

**Image build repair:** Two attempted builds with the old `PYTHONNOUSERSITE=1` `%test` failed after compilation,
first on dateutil and then on cofi; neither produced a new SIF. The pushed image-definition branch
`codex/nbtest-reference-image` at `193c5e6` removes the unnecessary venv-local dateutil install and pyfm2d
pin. Its `%test` uses `PYTHONUSERBASE=/nonexistent` and verifies both intended interpreters and image-owned
imports. Static syntax checks and an exact `%test` preflight against the existing Ceres SIF passed for both
interpreters at commit `193c5e6`. The rebuilt 5.0 GB SIF at
`/home/kitc/inlab-apptainer-nbtest-rebuild/inlab.py313.sif` completed its own `%test` and passed all seven
notebooks through the public wrapper at `env-a4a1e25bbc65`; the old image passed at `env-aa89cbd95bfa`.
Both runs exited 0 with clean Git status. The separate pyfm2d loader branch remains optional upstream work.

### Slice 2B.1: runtime context and provenance

**In scope**

- One runtime context per command: mode (`local` by default, `image` only when explicitly supplied), optional
  image path, complete environment document and stable short environment ID. Mode and environment ID describe
  provenance; neither is an approval gate for local blessing.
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
- The first Ceres attempts exposed Fedora's coupling between user-site support and `/usr/local` package
  visibility. The import-based requirement check correctly stopped before execution; its `pip check` hint is
  misleading when the import path is wrong. Redirecting `PYTHONUSERBASE` and using the image's Python resolved
  the imports without installing packages or changing the SIF. The resulting full `@smoke` run passed 7/7.

**Required changes to the 2B.1 draft (review 2026-11-26; completed locally 2026-11-27)**

Measured on a copy of the draft in fresh processes: the ID was stable for an unchanged environment, but a tracked
notebook edit, an unrelated commit and `MPLBACKEND=agg` in the shell each produced a different ID.

All five corrections below are present in the committed 2B.1 code and covered by the local acceptance above.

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

### Slice 2B.2: public mode and environment commands (DONE 2026-12-01)

- The root launcher reads a versioned, ignored `.local.json` through a standard-library-only host Python helper.
  `mode local|image [PATH.sif]` remembers the choice; image mode uses Apptainer's `--cleanenv`, the image's
  `python3`, a new private user base and private IPython/Jupyter directories. The image's own `PYTHONPATH` remains
  intact. The temporary directories are removed after the command.
- `env` prints current mode, environment ID, Python, system, cofi and package count; `env --json` prints the
  document; `env --diff` compares stable fingerprint fields with committed reference environments and explains
  that none exist yet. The environment document now records effective Python user-site settings for diagnostics
  without changing the stable ID. The missing-dependency hint names `python -m site` instead of `pip check`.
- Local checks passed: Bash/Python syntax, mode selection and remembered path, refusal of a nonexistent SIF,
  image launch arguments and exit-code propagation through a fake Apptainer, temporary-directory cleanup,
  `env` output and the no-references `--diff` path.
- On Ceres, `./nbtest mode image`, `env` and `run @smoke` succeeded with both SIFs. Each run completed 7/7
  notebooks with exit 0. The latest-run environment ID matched `environment.json`; all seven staged hashes,
  mode stamps and environment stamps matched state. Side-effect inspection was available, reported no changes,
  and the worktree remained clean. The new image ID differs from the old one; neither has been used to bless
  references yet.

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
