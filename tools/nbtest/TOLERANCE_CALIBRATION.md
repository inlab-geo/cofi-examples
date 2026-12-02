# Local tolerance calibration — 2026-12-02

This is a small local check, not a cross-platform tolerance estimate. Three notebooks were executed three times
each in the `cofidev` Python 3.12 environment on macOS arm64. All nine executions completed successfully. The
same `env-5ed8928acfff` environment ID was recorded for every run. The
staged notebook from every run and its log were saved under ignored
`tools/nbtest/state/tolerance_calibration_20261202/`; `analysis.json` contains the detailed measurements.
The committed reference for `linear_regression_reduced_likelihood.ipynb` still validates after these runs.

For each notebook, run 1 was compared with runs 2 and 3. The analysis compared numeric tokens only where the
surrounding text aligned, decoded and compared 400-pixel figures with RGB RMS, and separately counted changed
text or output structure. The numeric counts below exclude outputs whose text structure changed; they must not
be read as all numbers printed by a notebook.

| Notebook | Aligned numeric pairs | Failures at `rtol=1e-6`, `atol=0` | Failures at `rtol=1e-3`, `atol=0` | Max absolute numeric change | Figure pairs / max RMS | Other changes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Linear regression, reduced likelihood | 1,094 | 0 | 0 | 0 | 16 / 0 | No text or output changes |
| Xray tomography | 116 | 0 | 0 | 0 | 8 / 0 | 16 changing tqdm progress outputs |
| Slime mould optimiser | 92 | 45 | 30 | 0.0171 | 7 / 20.57 | 8 changed text outputs, 5 structural changes, 3 changed figure sizes |

Twenty-eight aligned reduced-likelihood values and 44 aligned xray values had reference magnitude below
`1e-6`; they were identical across these local runs. These data therefore do not establish a suitable absolute
tolerance near zero. Changing `atol` to `1e-8` or `1e-6` did not change the first two notebooks' pass counts;
the slime-mould notebook still had 45 or 44 failures at `rtol=1e-6` and 30 or 29 at `rtol=1e-3`.

## Decision for the first local comparator

- Set same-environment numeric `rtol` to `1e-6`, matching the maintainer's proposed range. Keep its `atol` at
  `1e-12` because no measured near-zero drift justifies widening it yet.
- Keep cross-environment numeric `rtol=1e-3` and `atol=1e-8` as provisional. These runs all used one machine
  and cannot establish cross-OS or cross-CPU variation.
- Keep the existing figure RMS thresholds for now. Decodability and output structure remain separate checks.
  The slime-mould changes are larger than a plausible numeric tolerance and include output and image-size changes.
- Handle xray's changing progress display as explicitly identified execution noise in the later comparison
  work; do not suppress scientific travel-time numbers. Investigate the slime-mould notebook's variability
  despite its seed arguments before using it as a strict scientific reference.

The current numerical comparator applies a relative and absolute bound together. A relative bound alone has no
useful allowance around a reference value of zero, so future calibration must include repeated near-zero values
from additional notebooks and the intended reference environments.
