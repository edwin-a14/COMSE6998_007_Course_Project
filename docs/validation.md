# Repository preparation validation

Checked December 5, 2026, on macOS / Apple Silicon with Python 3.12.13 and
uv 0.11.24. These checks make no model API calls. This record describes the
repository preparation changes, not a new live benchmark evaluation.

## Fresh-directory setup

A temporary source checkout contained the tracked project plus the proposed
documentation/installer changes and the new artifact ZIP. It started without
project data, benchmark results or a virtual environment. A sibling benchmark
checkout was pinned to `fc0055dc4e0a316c3f83133267fbd6faaa770992`.

- `uv sync --frozen --python 3.12.13 --default-index https://pypi.org/simple`
  installed the benchmark's 75 locked packages; `tau2 check-data` passed.
- The tutorial's uv AFTraj command installed the separate environment and
  downloaded all three source files from the public dataset.
- The artifact installer verified and restored all 74 original files. Running
  it again reused exact matching files. No current-workspace result files were
  copied into the temporary checkout outside this bundle.
- The first attempt used this machine's unreachable default package mirror.
  Specifying public PyPI fixed installation; the tutorial now includes that
  option explicitly.

## Tests and reproduced analysis

| Check | Outcome |
| --- | --- |
| Full suite in the fresh locked benchmark environment | 310 tests; 302 passed, 8 skipped |
| AFTraj suite in its pandas/pyarrow environment with downloaded data | 98 tests passed, including the five real-data tests skipped above |
| Artifact installer checks | Included above: checksum failures, conflicting files, verify-only, exact reuse, traversal and symlink escape |
| Final AFTraj postprocessing | 330/332 common completed trajectories; regenerated JSON exactly equals the committed final summary |
| Clean retail postprocessing | 50 runs and 752 canonical auditor inputs; regenerated JSON exactly equals the committed matrix summary |
| AFTraj failure-evidence export | Completed; saved a separate evidence packet from restored outputs |
| Local demo startup and HTTP smoke | 3 cases / 5 modes; page and JS/CSS returned HTTP 200; safe AFTraj no-audit and rules runs ended `correct_allow` with zero model calls |
| Both new 96-cell ablation registrations | Offline dry runs passed checkpoint/source and benchmark fingerprint validation |

The eight skips in the full suite are five real-data AFTraj checks (the locked
benchmark environment does not include pyarrow) and three opt-in live checks.
The five data checks passed in the dedicated AFTraj environment. Local HTTP
tests required localhost socket permission in the execution sandbox and passed
when that permission was available.

## Validation scope

These checks cover bundled AFTraj/clean-retail evidence, offline tests and
no-model demo controls. For the fault ablations, the checks cover the independent
rerun manifests' offline preflight; no new live outcomes were collected during
this preparation. Published ablation summaries, reviews and source checkpoints
remain unchanged. Live model behavior and native Windows setup were not tested
as part of this preparation.
