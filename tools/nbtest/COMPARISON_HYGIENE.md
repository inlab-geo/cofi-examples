# Output comparison audit (2026-12-04)

This audit uses the 44 notebooks found by `nbtest` discovery and repeat runs in the local
`cofidev` environment. It does not assert that every result is scientifically correct.
Notebook sources were not changed.

## What the notebooks expose

| Output class | Evidence | Current comparison boundary |
| --- | --- | --- |
| Displayed numbers and text | 317 `text/plain` values, plus streams | Numeric tokens use `rtol`/`atol`; surrounding text and numeric layout still matter. |
| Figures | 234 stored PNG displays | PNGs must decode; dimensions and resized pixels are compared. Their duplicate `<Figure size …>` repr is presentation text. |
| Rich display | 19 Markdown and 11 HTML values | Compare the actual rich content; xarray HTML section UUIDs are presentation identifiers. |
| Streams | 646 stdout and 1,951 stderr records | Keep substantive messages from both channels. Tqdm rates and elapsed time are presentation details; the final percent and count remain checked. |
| Execution errors | One saved `error` output | An uncaught cell exception stops the run and prevents blessing. The saved error is historical evidence, not a successful result. |
| Files | `caber_preprocessing` writes `caber_survey.npy` | The run records file side effects but does not yet compare file contents. |

Four checked-in notebooks have no saved outputs. Fresh execution may produce outputs, but
neither checked-in output counts nor a successful kernel exit prove scientific coverage.

## Repeat-run observations

- Reduced-likelihood regression: three saved local runs had 1,094 aligned numeric pairs
  and 16 image comparisons with no drift.
- Xray tomography: three saved local runs had 116 aligned numeric pairs and eight image
  comparisons with no drift; progress text changed in 16 places. After progress
  normalization, the first two runs have no output differences.
- Caber preprocessing: two isolated local runs completed. Each produced the same
  84,496-byte `caber_survey.npy` (SHA-256
  `39158fb8d5979d1ae51d146cfe490ddb4ffdc2de7ab5da7406341a0dbce5748d`),
  five identical comparison images, and the same meaningful output after masking
  temporary kernel paths and a Python object address. This file was inspected
  manually; `validate` does not yet compare its bytes.
- Sea-level regression: two local attempts reached an xarray HTML display but failed
  later in cell 67 because local ArviZ lacks `plot_trace_dist`. The HTML section UUID
  changed, and the displayed xarray numbers also changed. The notebook remains
  unblessable from this environment. Masking the UUID must not mask those numbers.
- Slime-mould sampler: three saved local runs showed 30 of 92 numerical pairs outside
  `rtol=1e-3`, plus structural and image-size differences. A general tolerance increase
  would hide real variation; this needs a notebook-specific review.
- The checked-in surface-wave tutorial has many intermediate progress frames, but a
  repeat execution was not attempted in this local audit because of its runtime.

## Rules exercised

Comparison now anchors unchanged code cells by source hash and pairs edited cells
by order within gaps. Adding prose does not shift the comparison; added and
removed code cells are structural changes rather than causing every later cell
to appear changed. It masks observed object addresses, site-package roots, temporary
`ipykernel` source paths, and xarray section UUIDs. It collapses consecutive tqdm-style
updates to completed and final incomplete counts. PNG and Markdown content take
precedence over their duplicate plain-text object repr. Raw references remain unchanged.

Deliberate controls confirmed that adding Markdown passes, changing a scientific number
is reported, removing an output is structural, an incomplete progress count is reported,
a different progress rate passes, and an invalid PNG is rejected. The repeat xray and
caber outputs have no differences under the new rules.

Fresh execution in the updated `cofidev` environment revealed 41
`application/vnd.jupyter.widget-view+json` outputs in the surface-wave tutorial;
the checked-in copy has none. Each widget view has a generated 32-hex-character
`model_id`. All 41 are recognized `Ray tracing` progress displays at 0/130.
The comparator masks the identifier only for recognized progress widgets, and
compares their label, percent and count exactly while ignoring elapsed time and
rate. A focused check confirmed that generated IDs compare equal while a changed
`version_major`, progress count, or non-progress widget ID remains a difference.
The reference retains the original widget JSON. Widget state held in notebook
metadata is not compared, so this rule does not assert the value of a general
interactive widget.

The first 43 successful notebooks in updated `cofidev` yielded 15,859 raw
output records. After the slime-mould repeat and the stream normalization below,
the current staged copies have 15,861 raw records and 1,049 comparison records;
the raw staged notebooks remain intact. The reduced-likelihood notebook ran
twice in the updated environment with zero text differences at the tight
numeric tolerance and eight pixel-identical figures. Its `kernel_full`
optimizer reported `Success: False` in both runs, compared with `True` in all
three saved runs from the older environment. The regular `validate` command
returned exit 1 against the older reference.

An alignment check inserted, removed, edited and moved code cells in temporary
comparison data. Unchanged later cells stayed paired; added, removed and moved
cells were structural. The existing reduced-likelihood reference still reported
the same 51 differences and no spurious structural or source mismatch.

An updated-environment slime-mould repeat exposed an output-count false positive:
one code cell's stdout was split into four records in one run and six in the
other. Comparison now joins adjacent ordinary stream chunks on the same channel
before counting outputs, while preserving stdout/stderr separation, rich outputs
and canonical progress frames. Focused checks reduced both versions of this cell
to one output; the existing reduced-likelihood comparison still reported the
same 51 differences. The slime-mould scientific values and figures still vary
outside global tolerances, so this does not make that notebook stable.

The same repeat changed three figure widths by one original pixel; the
400-pixel comparison images kept the same dimensions. The comparator now treats
only a one-pixel original bounding-box change as presentation drift, then still
compares decoded pixels. A larger original-size change or any resized-size
change remains structural. All three stochastic figures still exceeded the
image RMS limit.

After both presentation fixes, the updated-environment slime-mould repeat has
no structural difference, but still has 36 text differences at the broader
`rtol=1e-3` tolerance and three figures above the RMS limit. The differences
span solution, summary and plot cells. Skipping all of them would remove most
of the algorithm's evidence. A notebook-specific external scientific check
needs to be defined before any per-cell opt-out is accepted.

A same-environment pyGIMLi ERT repeat exposed presentation fields in substantive
stderr: timestamps, cache access details and paths, plus explicitly labelled
forward-calculation timings in stdout. One identical `relativeError` diagnostic
line moved within a stream. Comparison now normalises only those measured
fields and places that exact diagnostic line in a stable position while keeping
its content and count. Scientific data-error estimates, mesh counts and travel
times remain compared. The repeat then had zero text or structural differences
and six pixel-identical figures. Absolute cofi source warning paths in other
notebooks remain an untested cross-environment case.

## Remaining decisions

Keep uncaught execution errors and timeouts blocking. Merely reaching the last cell is
insufficient: `allow_errors=True` could preserve a failed calculation and let later cells
produce misleading output. Warnings or ordinary stderr text are not execution errors;
they are compared and remain visible. If a notebook intentionally demonstrates an
exception, decide on a narrow external policy for that exact cell and error before
allowing it to bless.

The runner now sets nbclient's `force_raise_errors` because `allow_errors=False`
alone still permits a cell tagged `raises-exception` to finish. A scratch notebook
with that tag and an intentional `ValueError` was confirmed to fail at cell 1.
Legacy staged copies containing an `error` output are also refused at blessing and
comparison, even if their saved status says `ok`.

Numeric tolerance applies to numeric tokens within exposed outputs, not to all scientific
state. A numeric-only comparison would miss missing outputs, failed kernels, changed
labels, corrupt figures and changed generated files. The next coverage pilot should
compare the existing `caber_survey.npy` artifact externally, without changing the
notebook, then decide whether a small tracked artifact rule is justified. Warning-path
and scientific-log volatility in other notebooks still need repeat-run evidence before
additional exclusions are added.

## Generated-file coverage pilot (2026-12-10)

Read-only inspection confirmed the existing tracked `caber_survey.npy` has the
same 84,496 bytes and SHA-256 as the two earlier isolated runs. It contains three
consecutive NumPy arrays: two scalar object arrays and a finite 2,822-element
`float64` array. A byte hash is a useful same-environment regression signal for
this file; numeric tolerances alone cannot describe its two object payloads.
The current `validate` command still compares notebook outputs, not this file.

The tracked and archived regenerated `three_survey_lines_lhs.npy` files each
contain six arrays with matching shapes and dtypes. Their first two arrays are
identical; the four numeric arrays differ substantially (maximum absolute
differences of 108, 590,983, 100.8 and 473,137). Their SHA-256 values differ.
An unconditional byte-equality rule would flag the notebook's stochastic
generation, while a global `1e-3` or `1e-6` numeric tolerance would also fail.
Before adding an artifact rule, define the scientific invariant for this
generator and decide which downstream files need exact bytes, array-level
tolerances or structural checks. These rules can read staged-run artifacts
externally; the notebook sources need no changes.

## Step 1 review (2026-12-14)

- A scratch notebook with a `raises-exception` tag and an uncaught `ValueError`
  failed at that cell, did not execute the following cell, wrote a failed staged
  copy and was refused by reference preflight. A synthetic legacy staged copy
  stamped `ok` but containing an `error` output was also refused. This confirms
  that reaching a later cell or an `ok` stamp alone cannot bless an error output.
- Focused positive and negative controls kept presentation-only object addresses,
  progress rates and adjacent stream chunk boundaries equivalent, while changed
  scientific numbers, progress counts, added code cells and stdout/stderr channel
  changes remained visible.
- Review found that PNG extraction converted to RGB before comparison, discarding
  transparency. An alpha-only change could therefore pass. Extraction now retains
  alpha separately while preserving the original RGB resize path. Comparison
  checks visible RGB on a white background and alpha, using the larger RMS.
  Palette PNG transparency is retained. An existing RGB snapshot still compares
  against an unchanged opaque output. All 33 current linear-regression staged PNGs
  are opaque; comparison-only validation kept its prior two passes and two
  stochastic changes. No example notebook or active reference was rewritten.
- Older RGB snapshots cannot prove what alpha their original outputs had. The
  known linear-regression pilot outputs are opaque; a historical transparent
  reference outside that measured set should be re-blessed before interpreting
  an alpha warning. Absolute cofi warning-path masking and generated artifact
  content checks still require separate measured evidence and scientific rules.
