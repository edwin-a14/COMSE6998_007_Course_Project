# Bounded infrastructure recovery of the reserved-test attempt

Status: all 567 additional attempts have completed. The matched comparison
contains 330 trajectories, with two truncated responses retained as failures.
See [the final results and initial failure analysis](aftraj-final-results.md).

The original [332-trajectory attempt](aftraj-final-test.md) was compromised by
provider errors. A subsequent synthetic access check returned allow using
792 input and 76 output tokens in 3.83 seconds. That establishes current access
for a small request, not sufficient throughput for all recorded prefixes.

The [recovery registration](../experiments/aftraj/test-full332-recovery-v1.json)
defines a separate, bounded infrastructure recovery protocol. This is not an
independent rerun. It reuses every completed original row, whether the verdict
was correct or incorrect, and leaves the original truncated audit failed.
It does not change the prompt, model, routing, context, labels, output budget,
timeout, scan order within a trajectory, or cohort.

| Mode | Completed originals reused | Backend failures eligible | Non-backend failures retained |
| --- | --- | --- | --- |
| allow-all | 332 | 0 | 0 |
| rules | 332 | 0 | 0 |
| selective-semantic | 329 | 2 | 1 |
| general-hybrid | 96 | 236 | 0 |
| continuous-semantic | 3 | 329 | 0 |
| Total | 1,092 | 567 | 1 |

Each eligible trajectory receives **at most one additional execution** from its
beginning. There is no per-request retry. The first recorded result from this
execution is final, including any false block or new failure. The transport
waits five seconds after each request finishes before issuing the next one,
across trajectories and modes. Any new backend error pauses the entire run
after saving that attempt; it does not continue through hundreds of failures.
Pacing reduces request bursts but cannot guarantee token-limit capacity.

## Run from the project root

Preparation imports the preserved rows and validates hashes without requests:

```sh
uv run --no-project --python 3.12.13 \
  --default-index https://pypi.org/simple \
  --with-requirements aftraj/requirements-final-recovery.txt \
  python -B -m aftraj.recover_eval --prepare --resume
```

Run or resume the registered live recovery:

```sh
uv run --no-project --python 3.12.13 \
  --default-index https://pypi.org/simple \
  --with-requirements aftraj/requirements-final-recovery.txt \
  python -B -m aftraj.recover_eval --live --resume \
  --env-file ../tau2-bench/.env
```

The key package versions are pinned to those recorded by all three original
model modes; live execution refuses a different Python/package environment.
The original manifest, source data, original implementation, all ten raw
output files, recovery code and eligible IDs are validated before requests.
Keep the original `results/aftraj/test-full332-v1` directory present.

If the run pauses, inspect the printed safe category/code and Retry-After
interval, then resolve the provider issue before resuming. A recorded failed
additional attempt is not retried again. Remaining eligible IDs can continue
with the same command after the provider issue is resolved. No completed
verdict is discarded or rerun to improve its score.

## Files and interruptions

Outputs go to `results/aftraj/test-full332-recovery-v1`:

- `attempts.jsonl` is the append-only recovery ledger. Each execution is
  reserved and flushed to disk before any requests, followed by its result.
- `progress.json` reports remaining IDs, reserved attempts, failed counts,
  and interruptions with unknown usage.
- Per-mode `per_sample.jsonl` and `results.json` are derived snapshots combining
  unchanged original rows with recorded additional attempts. Before all eligible
  IDs are attempted, these snapshots are explicitly partial via `recovery.pending`.
- `comparison.md` is written only after all eligible attempts are consumed.

`--resume` skips every reserved ID. If an interruption left a reservation with
no complete result, its outcome and usage remain unknown; the attempt is
consumed and the trajectory remains failed. This strict bound prevents hidden,
unlimited reexecutions after interruptions. The ledger is authoritative and
the snapshots can be regenerated. Do not edit/delete it to reset a budget.

Live execution exits nonzero when paused or when failed rows remain, even
after every eligible ID has been attempted. The original truncated response
already guarantees at least one retained failure. A saved comparison can
therefore coexist with a nonzero exit status.

## Reporting

Report the failed v1 attempt and this infrastructure recovery together. Quality
uses the common completed cohort after the single additional attempt budget;
report its size, domain/label distribution, and all per-mode failure counts.
The maximum possible common cohort is 331 because one original truncation
is deliberately retained. Successful recovery is not guaranteed.

Report calls and latency across the original AND additional attempts. Token
totals remain unknown wherever the provider failed to return usage in v1;
successful later calls cannot reconstruct that missing information. An
interrupted reserved attempt also makes request counts/usage unknown; the
reported interface-call count is then marked as a lower bound. Do not report
unknown totals as zero or claim a complete token-cost comparison from them.
These totals also reflect different numbers of infrastructure failures and
reexecuted prefixes across modes; they are experiment costs, not a clean
measurement of the policies' steady-state efficiency.

Reexecuting a failed trajectory also regenerates earlier auditor judgments
within that trajectory; these may vary at temperature zero. Reusing successful
first attempts and repeating backend-failed attempts must therefore be disclosed.
There is no selection by correctness and no retuning on these test outcomes.

The validated results, complete error census and seven illustrative reviews
are now recorded. Add their findings and limitations to the final
report/presentation; broader manual review is separate from this initial analysis.
