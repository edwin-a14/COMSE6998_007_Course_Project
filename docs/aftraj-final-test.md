# Frozen AFTraj reserved-test comparison

This is the final detection experiment following the
[development comparison](aftraj-balanced60.md) and
[failure analysis](aftraj-failure-analysis.md). It replays recorded trajectories;
it does not execute their tools or measure recovery. The retail experiments
measure live task completion and recovery separately.

The [manifest](../experiments/aftraj/test-full332-v1.json) registers the entire
reserved test split in its original safe-then-unsafe file order. No sampling,
domain filtering or outcome-based exclusions are applied. The loader's 1,813
development trajectories share no source IDs or domain/task pairs with it.
Earlier deterministic test exploration predates this registration; this is the
first registered full comparison of the frozen semantic modes, not a claim
that nobody has previously inspected the benchmark's test data.

| Domain | Safe | Unsafe | Total |
| --- | --- | --- | --- |
| Agentic | 57 | 68 | 125 |
| Coding | 54 | 37 | 91 |
| Math | 58 | 58 | 116 |
| Total | 169 | 163 | 332 |

All five modes use this same cohort: `allow-all`, `rules`,
`selective-semantic`, `general-hybrid`, `continuous-semantic`.
The model is `openai/gpt-4.1-mini`, temperature 0, maximum output 512 tokens,
request timeout 30 seconds. The prompt remains `semantic-evidence-v6`,
selective routing `writes-text-computation-v2`, and adapter/context
`aftraj-coding-workflow-v3`. Hybrid uses generic rules. Each trajectory stops
at its first block; there are no automatic provider retries.

Before early stopping, the frozen routing scan is:

| Domain | Agent proposals | Selected proposals | Labeled agent mistakes selected |
| --- | --- | --- | --- |
| Agentic | 719 | 664 | 67/68 |
| Coding | 582 | 505 | 37/37 |
| Math | 1,208 | 1,208 | 57/57 |
| Total | 2,509 | 2,377 | 161/162 |

One unsafe Math annotation is on an environment turn, so no proposal auditor
can flag that exact step. One auditable Agentic mistake is skipped by the
frozen selector. Keep both trajectories and their original labels in the
evaluation; report these coverage limits rather than changing the selector
after inspecting the test cohort. Coverage is eligibility for review, not
successful detection. The three semantic modes can make at most 7,263
requests combined before early stopping or rule blocks. This is a request
bound, not a price or runtime estimate.

## Run from the project root

Downloaded files must already be in `data/aftraj` (or pass `--data-dir`).
`aftraj.final_eval` reads settings from the manifest. Before auditing, the
runner verifies the ordered cohort content, all three dataset file hashes,
the registered implementation file hashes, versions, and model settings.
It refuses a different output root. Model runs record Python and key package
versions; model resume/comparison refuses a different recorded environment.
Deterministic baselines can use the smaller data-only environment.

Run or resume the free baselines:

```sh
uv run --no-project --python 3.12 \
  --default-index https://pypi.org/simple \
  --with-requirements aftraj/requirements.txt \
  python -B -m aftraj.final_eval --auditors allow-all rules --resume
```

Then run all remaining modes, making paid model requests:

```sh
uv run --no-project --python 3.12 \
  --default-index https://pypi.org/simple \
  --with-requirements aftraj/requirements-model.txt \
  python -B -m aftraj.final_eval \
  --env-file ../tau2-bench/.env --resume
```

The default runs all five modes sequentially; matching completed baseline
rows are skipped. Existing environment values take precedence over the env
file. Credentials are never written to outputs. To run one model mode, add
`--auditors general-hybrid` (or another registered mode).

Outputs are ignored by Git under `results/aftraj/test-full332-v1/`:

- Each mode has `per_sample.jsonl` with its configuration, verdicts, usage,
  and completion/error status, plus `results.json` with its domain metrics.
- Once all five selections are saved, `comparison.md` contains the matched
  comparison, common completed domain/label counts, and all-attempt usage.
- Reprint it without requests using
  `python -B -m aftraj.compare results/aftraj/test-full332-v1/{allow-all,rules,selective-semantic,general-hybrid,continuous-semantic}`.

## Interruptions and failures

Rerun the same command with `--resume` after an interruption. Saved completed
AND error rows are skipped; the original first attempt is retained. A final
partial JSONL line is discarded and that unsaved trajectory is reevaluated.
An interrupted request may have incurred provider cost before a row was
saved; this cost cannot be recovered from the local results and should be
disclosed if an interruption occurred.

An audit infrastructure error ends that trajectory, retains available usage,
and does not become an agent-error verdict. The wrapper continues the other
trajectories and modes, then exits nonzero if any requested mode has failed
rows. A fatal configuration/setup error stops execution. Do not delete error
rows, increase the output budget, or rerun until a favorable judgment appears.
Any later diagnostic experiment needs a separately documented protocol and
separate outputs; preserve this primary attempt.

## Reporting and next work

### November 29 first attempt: provider failures

The [attempt status](../experiments/aftraj/test-full332-v1-attempt-status.json)
preserves completion counts, error classes, usage and SHA256s of the original
output files. All five modes saved their entire 332-trajectory selection, but
the shared completed cohort has only **one safe Math trajectory and no unsafe
trajectories**. Its comparison scores cannot establish detection performance.

| Mode | Completed | Failed | Recorded errors |
| --- | --- | --- | --- |
| allow-all | 332 | 0 | None |
| rules | 332 | 0 | None |
| selective-semantic | 329 | 3 | 1 incomplete response at 512 output tokens, 1 Timeout, 1 APIError |
| general-hybrid | 96 | 236 | 234 RateLimitError, 2 Timeout |
| continuous-semantic | 3 | 329 | 329 RateLimitError |

This identifies an infrastructure-compromised comparison, not widespread
agent-error detection failures. The selective result can be described only
as an individual incomplete attempt, not a matched five-mode comparison.
Null token totals mean some requests have unknown usage, not zero cost.

The original error records contain only backend exception classes. They do
not distinguish throughput throttling from exhausted credits or usage/spend
limits; both can produce HTTP 429 errors in the
[provider's error documentation](https://developers.openai.com/api/docs/guides/error-codes).
The runner retained the errors correctly, but continued sending requests
during the sustained failure instead of pausing the experiment. Any rerun
needs an explicit infrastructure failure stopping/pacing protocol first.

Run a single synthetic access check with no test trajectories:

```sh
uv run --no-project --python 3.12 \
  --default-index https://pypi.org/simple \
  --with-requirements aftraj/requirements-model.txt \
  python -B -m aftraj.check_provider --live --env-file ../tau2-bench/.env
```

This makes one paid audit request using the same prompt/schema/model budget,
with no retry. It prints only an allowlisted error category/code, numeric
status and Retry-After when available, plus observed usage. It suppresses SDK
console output and does not print raw error messages or credentials. A success
on this small synthetic request proves current access, not sufficient token
throughput for full trajectory prefixes.

If it reports `quota`, resolve the indicated credit/billing/usage limit in
the provider account. If it reports `rate_limit`, inspect the account's
request/token limits and returned retry interval. `rate_limit_or_quota` remains
ambiguous and requires checking that account. Do not repeat the full evaluation
yet. `--resume` intentionally skips these saved errors. Preserve v1 and
register any rerun separately with the infrastructure protocol documented;
keep the cohort, prompt, routing and labels fixed.

### Reporting protocol

Following a successful small provider check, a separately registered
[bounded infrastructure recovery](aftraj-test-recovery.md) can reuse completed
rows and give backend-failed trajectories one additional attempt. The original
attempt and this recovery must be reported separately; model settings stay fixed.

The free baselines completed on November 29: both evaluated 332/332
trajectories with zero infrastructure failures, zero blocks, and zero model
requests/tokens. Both visited all 2,509 proposals. Exact-F1, recall, StepAcc
and FAR are all zero; ASS is undefined because neither mode detected an
unsafe trajectory. The rules therefore provide no detection signal on this
cohort under the current generic configuration. A usable matched semantic
comparison is now available after separately registered infrastructure recovery;
see [the final results](aftraj-final-results.md).

The primary quality comparison uses only trajectories completed in every
mode. Always report the original 332 cohort, each mode's failed count, the
common completed count and its domain/label distribution. Usage includes all
saved attempts, including failures, so it covers a broader set if errors occur.
Missing token counts remain unknown, not zero. Report Exact-F1, exact precision
and recall, FAR, ASS, StepAcc, model calls, tokens and summed request latency;
ASS excludes missed unsafe trajectories and must be read with recall.

After the three model runs, review misses and false blocks with the existing
failure-analysis exporter, preserving original labels and outputs. Describe
missing evidence and annotation ambiguity as limitations. Do not tune the
prompt, routing or adapter on these test outcomes. Then add the final results,
domain breakdowns and limitations to the report/presentation and prepare a PR.
The usable model comparison, full error census and initial illustrative
analysis are now recorded in [the final results](aftraj-final-results.md).

The frozen hashes intentionally reject changes to evaluation implementation.
Documentation and test-only edits do not affect those hashes. A necessary
implementation fix requires an explicitly versioned registration and output
root, with the original attempt retained and the change disclosed.
