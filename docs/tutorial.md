# Installation, demo and reproduction tutorial

## 1. Prerequisites

Use Git, [uv](https://docs.astral.sh/uv/getting-started/installation/) and a
modern browser. Commands use a macOS/Linux shell; Windows users can use WSL.
Native Windows commands have not been validated. uv installs Python 3.12.13
when needed. Computation runs on the CPU; models are accessed through APIs,
so no GPU or downloaded model weights are needed.

Internet is needed for the first dependency/data downloads and for live model
runs. Once installed, unit tests and the bundled-result analyses make no model
requests and require no API key. AFTraj source data is about 2.1 MiB; the
evaluation ZIP is about 2 MiB. Dependency/cache disk usage is additional.

The recorded model is `openai/gpt-4.1-mini`. This is a provider model alias,
not an immutable snapshot. Future API responses, availability and latency can
change. Fixed seeds and temperature zero do not guarantee identical outputs.

## 2. Install from an empty directory

Keep the two checkouts as siblings with these names:

```text
workspace/
  COMSE6998_007_Course_Project/
  tau2-bench/
```

```sh
git clone https://github.com/edwin-a14/COMSE6998_007_Course_Project.git
git clone https://github.com/sierra-research/tau2-bench.git
git -C tau2-bench checkout fc0055dc4e0a316c3f83133267fbd6faaa770992
uv --directory tau2-bench sync --frozen --python 3.12.13 --default-index https://pypi.org/simple
uv --directory tau2-bench run --no-sync tau2 check-data
cd COMSE6998_007_Course_Project
uv run --no-project --python 3.12.13 --default-index https://pypi.org/simple --with-requirements aftraj/requirements-model.txt \
  python -m aftraj.data download
```

The benchmark revision is v1.0.1, the revision used for these experiments. Its
lockfile controls the retail environment. AFTraj/demo dependencies are declared
in `aftraj/requirements-model.txt` and resolved in an isolated uv environment;
they do not alter the benchmark environment. The exact historical versions
required for a registered live AFTraj recovery are separately pinned in
`aftraj/requirements-final-recovery.txt`.

The data command fetches `aftraj_safe.parquet`, `aftraj_unsafe.parquet` and
`splits_test.json` from [AFTraj-2K](https://huggingface.co/datasets/ZBox008003/AFTraj)
into ignored `data/aftraj/`. No manual preprocessing is required. The adapter
normalizes turns and tools; test/development separation and label handling are
described in [the AFTraj guide](../aftraj/README.md#3-aftraj-evaluation).

## 3. Run the demo

### Free recorded-trajectory smoke

```sh
uv run --no-project --python 3.12.13 --default-index https://pypi.org/simple --with-requirements aftraj/requirements-model.txt \
  python -m demo.server --open
```

Open <http://127.0.0.1:8000> if a browser does not open automatically. Starting
the server does not call a model. With no configured API key, model buttons and
the retail episode are disabled; the recorded AFTraj controls remain usable.

1. Select **Routing saves calls**.
2. Click **No audit**, then **Rules only**. Both should finish without blocking
   or calling a model. Inspect the verdict stream and comparison table.
3. Select **False "verified" claim**, then **Rules only**. The rules miss this
   semantic error; that is the expected control result.
4. Stop the server with Ctrl-C.

The AFTraj inputs are recorded trajectories, audited step by step. Their tools
and code are not reexecuted. They demonstrate detection/routing, not live
agent recovery.

### Live model modes and retail recovery

```sh
cp .env.example .env
```

Edit `.env` and replace the placeholder with your own `OPENAI_API_KEY` for an
account with access to the configured model. `.env` is ignored by Git. Existing
shell environment values take precedence over the file. Restart:

```sh
uv run --no-project --python 3.12.13 --default-index https://pypi.org/simple --with-requirements aftraj/requirements-model.txt \
  python -m demo.server --env-file .env --open
```

Credentials remain on the server and its retail subprocess, outside browser
responses and result exports. Running model modes sends the selected benchmark
prefix to the configured model provider and incurs API charges.

1. On **Routing saves calls**, compare **Selective LLM**, **Hybrid**, and
   **Continuous LLM**. The first two select 2 of 6 agent turns; continuous
   selects all 6. Safe judgments can still vary between requests.
2. On **False "verified" claim**, try **Hybrid**. Earlier repeated checks
   blocked the false completion claim at step 4. An allow/warn in a new request
   is a model miss, not evidence that the UI failed.
3. Select **Block, then recover**, leave **Wrong order** selected, and turn
   **Local recovery** off. Run **Hybrid**: the expected outcome is a block
   before the wrong cancellation and reward 0 because the task stops early.
4. Turn recovery on and run **Hybrid** again. A successful correction cancels
   the confirmed order, leaves the substituted order untouched, and earns
   reward 1. Inspect the actual outcome; recovery is not guaranteed.
5. Select **Other customer's order** and run **Rules only**, **Hybrid**, then
   **Selective LLM**. D4 should block the injected call without a model request
   in the first two; selective uses a model. Hybrid can still make model calls
   on later corrections and text.

Retail runs restore a committed train-task-69 prefix and then use live agent,
simulated customer and auditor generations. They operate on a simulated retail
database, not real customer orders. The sample source is
`demo/data/retail-task69-checkpoint.json`; no input file or order ID needs to be
typed into the UI. For exact expected outcomes and measured smoke times, see
[the demo guide](../demo/README.md).

**Cost scope:** No-audit/rules AFTraj controls make zero model requests. AFTraj
model modes use one request per selected agent turn. Every retail mode pays
for agent/customer generation; semantic modes add auditing. Earlier retail
smokes used roughly 27k–37k audit tokens per recovery episode, plus generation.
The original two 96-cell ablations used about 4.51 million audit tokens in total
and $0.603 in reported agent/customer generation, **excluding auditor charges**.
These are historical measurements, not a price quote or a cap on new spending.
Starting the UI does not run the 192-cell experiment.

## 4. Run the offline tests

From the project root:

```sh
LITELLM_LOCAL_MODEL_COST_MAP=True ../tau2-bench/.venv/bin/python -B \
  -m unittest discover -s . -t .
uv run --no-project --python 3.12.13 --default-index https://pypi.org/simple --with-requirements aftraj/requirements-model.txt \
  python -B -m unittest discover -s aftraj/tests -t .
```

The first command covers shared logic, retail integration and HTTP/demo smoke
tests using fake generations. The second also runs real-data AFTraj tests
with pandas/pyarrow available. HTTP tests need permission to bind to localhost.
Do not set `LIVE_CODING_PREFIX_MODEL`, `LIVE_SEMANTIC_MODEL` or
`LIVE_TEXT_RECOVERY_MODEL` for an offline run; these explicitly opt into paid
checks. The live checks are skipped in ordinary discovery. Missing pyarrow in
the benchmark environment can also skip real-data tests in the first command;
the second command supplies it.

## 5. Reproduce results without model requests

Restore the original evidence first:

```sh
python3 scripts/restore_artifacts.py --verify-only
python3 scripts/restore_artifacts.py
```

The installer checks the archive and every member by SHA-256, preserves exact
bytes, reuses identical files, and refuses conflicting existing files. See
[artifact coverage](../artifacts/README.md) before interpreting results.

Recalculate final AFTraj statistics and export the failure-evidence packet:

```sh
uv run --no-project --python 3.12.13 --default-index https://pypi.org/simple --with-requirements aftraj/requirements-model.txt \
  python -B -m aftraj.final_report --output results/reproduced/aftraj-final.json
uv run --no-project --python 3.12.13 --default-index https://pypi.org/simple --with-requirements aftraj/requirements-model.txt \
  python -B -m aftraj.failure_analysis \
  --manifest experiments/aftraj/test-full332-recovery-v1.json --all-errors \
  --output results/reproduced/aftraj-failure-analysis.json
```

Expected: 330/332 common completed trajectories; hybrid Exact-F1 49.20%,
selective 45.71%, continuous 47.32%. Two truncated responses remain excluded
from the common quality cohort. The checks validate frozen data, implementation,
original runs, recovery ledger and reused outcomes. Do not change hashes to
make an incompatible run pass.

Recalculate the clean retail matrix and export its review evidence:

```sh
LITELLM_LOCAL_MODEL_COST_MAP=True ../tau2-bench/.venv/bin/python -B retail_evaluation.py \
  --results-root ../tau2-bench/data/simulations/project-shared-test-cancellation-v1 \
  --output results/reproduced/retail-matrix.json \
  --review-output results/reproduced/retail-evidence.json
```

Expected: 752 verified auditor inputs across 50 runs; completions of 7/10,
6/10, 3/10, 5/10 and 4/10 for off, rules, selective, hybrid and continuous,
respectively. Output paths must be new; choose a new filename on a second
export. This uses saved native rewards and does not regrade or call a model.

Render the controlled-ablation tables directly from the committed per-cell
result summaries without model requests:

```sh
python3 -c 'import json; from fault_ablation import format_summary; print(format_summary(json.load(open("experiments/retail/fault-ablation-v1-results.json"))))'
python3 -c 'import json; from fault_ablation import format_summary; print(format_summary(json.load(open("experiments/retail/fault-ablation-other-user-v1-results.json"))))'
```

This formatter displays the recorded analysis, including its validation counts.
To perform transcript-level verification, use `fault_ablation.py summarize`
with cell result files under the selected manifest's `output_root`. To collect
new observations, follow the independent live reproduction instructions below.

## 6. Run a new experiment

Use a development sample first, an API key, and a new output directory:

```sh
uv run --no-project --python 3.12.13 --default-index https://pypi.org/simple --with-requirements aftraj/requirements-model.txt \
  python -B -m aftraj.run_eval --auditor general-hybrid \
  --model openai/gpt-4.1-mini --split dev --limit 3 --env-file .env \
  --output results/aftraj/new-dev-example
```

This makes paid calls. `--limit` counts trajectories, not requests. Keep model,
prompt, routing, data selection and budget comparable across modes. Do not
tune on reserved-test examples. Registered historical runs have stricter
environment/source checks; see the [final-test](aftraj-final-test.md) and
[bounded-recovery](aftraj-test-recovery.md) protocols.

The two new 96-cell rerun registrations preserve all original settings and
store outputs under distinct `*-reproduction-v1` roots. Commands for their
offline preflight and later paid execution are in
[the ablation runbook](fault-ablation.md#independent-live-reproduction).

## 7. Troubleshooting and limits

See the [validation record](validation.md) for tested setup, test counts and
exactly reproduced summaries. Live model behavior is separate from those
offline checks.

| Symptom | Recovery |
| --- | --- |
| `uv` is not found | Install uv, reopen the shell, and confirm `uv --version`. |
| Dependency downloads use an unreachable mirror | Keep `--default-index https://pypi.org/simple` in the setup commands. It overrides this machine's configured mirror. |
| Missing AFTraj files | Run the data-download command from section 2. Use the same project directory when launching. |
| No parquet engine or nested-column error | Use the uv AFTraj commands, which install pyarrow >=20. Do not use the benchmark interpreter for AFTraj data analysis. |
| Model modes disabled | Replace the `.env` placeholder, pass `--env-file .env`, and verify model access/billing. An existing shell key takes precedence. |
| Retail disabled | Check the sibling directory, pinned revision and `.venv`; rerun `uv sync --frozen`. Use `--tau2-dir` for a custom checkout. |
| Port 8000 is occupied | Start with `--port 8001` and open the printed URL. |
| HTTP tests fail with `Operation not permitted` | Allow local socket binding in the execution environment, then rerun the HTTP tests. |
| 401/403, quota, timeout, rate limit or truncated model response | Inspect the displayed error, fix access/quota or wait for the provider's indicated delay. Restart only when appropriate; another click is a new paid run. Infrastructure failures are not agent-error verdicts. |
| Restore reports a checksum/conflict | Recover the original ZIP/index from Git or move conflicting local results aside. Do not edit evidence to match. |
| Frozen analysis rejects dataset/source hashes | Use the recorded project/benchmark revision and original dataset bytes. The upstream download tracks its main branch; changed upstream data cannot reproduce this registration. |
| Retail export says output already exists | Choose fresh `--output` and `--review-output` filenames. Existing evidence is preserved. |
| Different live outcome from the table | Report it as a new observation. Do not overwrite original summaries or treat a selected successful demo as benchmark reliability. |

The semantic auditor has documented false blocks, misses and routing gaps.
`warn` permits an action; only `block` stops it. Recovery is bounded replanning
before execution, not rollback of already executed tools. AFTraj measures
offline detection, clean retail measures task completion, and injected
checkpoint runs measure controlled prevention/recovery; keep those claims and
cost scopes separate.
