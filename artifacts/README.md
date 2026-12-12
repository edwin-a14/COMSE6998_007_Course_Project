# Evaluation artifacts

`evaluation-v1.zip` is a portable copy of **original recorded outputs**, not
regenerated model judgments. It contains 74 files (about 2 MiB compressed):

| Group | Files | Coverage |
| --- | --- | --- |
| `aftraj/test-full332-v1/` | 11 | Five original modes: per-sample verdicts/configuration, result summaries and comparison |
| `aftraj/test-full332-recovery-v1/` | 13 | Five bounded-recovery modes, original attempt ledger, progress and comparison |
| `retail/project-shared-test-cancellation-v1/` | 50 | Every original clean retail matrix cell, including failures and rejection diagnostics |

`evaluation-v1-index.json` records the archive SHA-256 and each member's exact
SHA-256 and byte length. These files preserve original provider failures,
unfavorable results and unknown usage. Only named result files are bundled;
credential files, runtime logs, caches and local environments are excluded.
The retail data represents simulated benchmark customers and tools.

## Restore and verify

From the project root, using Python 3.12:

```sh
python3 scripts/restore_artifacts.py --verify-only
python3 scripts/restore_artifacts.py
```

The first command makes no changes. The second restores `aftraj/` members to
this project's ignored `results/aftraj/`, and `retail/` members to the sibling
`../tau2-bench/data/simulations/`. Pass `--tau2-dir /path/to/tau2-bench` to use
another checkout. Matching existing files are reused; different files cause
an error before restoration writes anything. Move conflicting runs aside
rather than overwriting evidence. Both commands make no network/model requests.

Source AFTraj parquet files are **not redistributed** in the ZIP. Download
them using the [tutorial](../docs/tutorial.md), which also shows how to regenerate
the final tables and failure-analysis packet. The frozen analysis validates
the downloaded bytes against the recorded dataset hashes; a changed upstream
dataset is an error, not a reason to relax the checks.

## Fault-ablation evidence and live reproduction

The original two 96-cell ablations have committed
[wrong-order](../experiments/retail/fault-ablation-v1-results.json) and
[other-customer](../experiments/retail/fault-ablation-other-user-v1-results.json)
per-cell metric summaries, qualitative reviews and six byte-preserved source
checkpoints. Inspect the recorded outcomes and render their tables without
API calls using the [tutorial](../docs/tutorial.md#5-reproduce-results-without-model-requests).
For transcript-level verification, `fault_ablation.py summarize` reads cell
result files from the selected manifest's `output_root` and reconstructs the
auditor evidence before aggregating metrics.

Separate `fault-ablation-reproduction-v1.json` and
`fault-ablation-other-user-reproduction-v1.json` manifests register independent
reruns with the same checkpoints, seeds and settings, plus original-manifest
and implementation fingerprints. Follow the
[live reproduction runbook](../docs/fault-ablation.md#independent-live-reproduction)
to generate a new set of cell results. Live runs make paid API requests using
recorded benchmark prefixes. Their outcomes belong to a separate reproduction;
provider variability means they need not match the published observations.
