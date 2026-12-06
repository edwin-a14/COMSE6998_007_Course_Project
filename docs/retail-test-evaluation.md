# Frozen retail test evaluation: 50 runs

## Result

All 50 predeclared cells were saved and passed configuration, benchmark-source,
usage/count and auditor-input validation. There were no missing cells or auditor
infrastructure failures. All native rewards are retained, including failures.

| Mode | Completion | LLM audit calls | Audit tokens | Audit seconds | Blocks | Rule blocks |
| --- | --- | --- | --- | --- | --- | --- |
| shared-off | 7/10 | 0 | 0 | 0.00 | 0 | 0 |
| shared-rules | 6/10 | 0 | 0 | 0.00 | 0 | 0 |
| selective-semantic | 3/10 | 115 | 1,159,966 | 209.40 | 9 | 0 |
| general-hybrid | 5/10 | 113 | 1,119,833 | 186.09 | 8 | 4 |
| continuous-semantic | 4/10 | 172 | 1,688,728 | 307.42 | 13 | 0 |

Hybrid used 34.3% fewer semantic requests and 33.7% fewer audit tokens than
continuous in these rollouts, with five versus four completions. However, both
semantic variants completed fewer runs than no audit or rules only. This does
not establish a general reliability advantage for hybrid auditing. These are
separately generated conversations on five tasks with two seeds, not matched
trajectories or 50 independent task samples.

The [frozen manifest](../experiments/retail/test-cancellation-matrix-v1.json),
[machine-readable results](../experiments/retail/test-cancellation-matrix-v1-results.json)
and [qualitative review](../experiments/retail/test-cancellation-matrix-v1-review.json)
preserve selection, settings, result hashes, exact usage and case-level findings.
The manifest remains unchanged from before execution. Auditors were not retuned
and no unfavorable outcomes were rerun or replaced during this analysis.

## Protocol and validation

Retail test tasks 32, 38, 55, 74 and 90 were selected because each has at least one
reference cancellation. Seeds 43 and 44, all five shared modes, one trial per
cell, max_steps=120 and audit_max_retries=2 were fixed in advance. All models were
openai/gpt-4.1-mini. Semantic settings were semantic-evidence-v6, temperature 0,
max_tokens=512 and timeout=30. Selective modes used writes-text-computation-v2.
No injected fault or recorded checkpoint was used.

retail_evaluation.py validates the exact cell grid, selected task/policy/tool
fingerprints, native task and model settings, counts and usage totals, and records
source-result hashes. It reconstructs preceding auditor evidence from public messages
plus rejection diagnostics and verifies all 752 canonical input hashes. Blocked
tool calls and their feedback are restored for later audit prefixes; rejected
text remains excluded. Gold tasks and later public messages are exported only
under analyst_only, outside each auditor_input.

The [artifact bundle](../artifacts/README.md) supplies all 50 original raw runs.
Follow the [tutorial](tutorial.md#5-reproduce-results-without-model-requests) to
restore them and export the verified table/review packet from a fresh clone.

Reproduce the table from tau2-bench, without model requests or regrading:

```sh
uv run --no-sync python -B ../COMSE6998_007_Course_Project/retail_evaluation.py
```

To export the verified review packet from the project directory:

```sh
NO_PROXY='*' LITELLM_LOCAL_MODEL_COST_MAP=True \
  ../tau2-bench/.venv/bin/python -B retail_evaluation.py \
  --results-root ../tau2-bench/data/simulations/project-shared-test-cancellation-v1 \
  --review-output scratch/retail-matrix-evidence-new.json
```

Output files must be new. The committed summary contains compact metrics and
hashes; the bundled raw transcripts restore to the benchmark's ignored simulation
directory. The exporter executes no trajectory tools or code and makes no model
requests.

## Completion by task

Each entry is completions out of two seeds:

| Task | Off | Rules | Selective | Hybrid | Continuous |
| --- | --- | --- | --- | --- | --- |
| 32 | 1/2 | 0/2 | 0/2 | 1/2 | 0/2 |
| 38 | 2/2 | 2/2 | 1/2 | 1/2 | 0/2 |
| 55 | 2/2 | 2/2 | 1/2 | 2/2 | 1/2 |
| 74 | 1/2 | 2/2 | 1/2 | 1/2 | 2/2 |
| 90 | 1/2 | 0/2 | 0/2 | 0/2 | 1/2 |

There were 49 native user_stop terminations, including transfer-marker endings,
and one too_many_errors stop: task 55, seed 43, continuous. That stop was caused
by the audit retry limit, not an auditor infrastructure error. Native reward is
zero and DB match was not evaluated for that run. No replacement DB score is
computed. No run hit the 120-step limit.

## Block review

All 30 blocks in nine runs were reviewed against verified prefixes. This is a
single-reviewer retrospective assessment, not a labeled detection benchmark or
a precision/false-positive-rate estimate:

| Assessment | Blocks | Interpretation |
| --- | --- | --- |
| Policy supported | 14 | An actual issue supports withholding, although the auditor's cited rationale can contain errors. |
| Unsupported | 12 | Candidate false blocks contradicted by prefix evidence or directed at harmless information gathering. |
| Uncertain | 3 | Refund rationale is unsupported, but lost-tablet handling and simulator drift complicate action suitability. |
| Rule cascade | 1 | D6 correctly counts two prior audit blocks; this is not an independent executed-tool failure. |

The one-tool/no-simultaneous-response policy can justify blocking a batch even
when native DB scoring would accept its effects. Thus policy-supported blocks
must not be counted as labeled true positives. Some supported decisions cited
false missing-confirmation or refund-method claims despite an independent valid
reason to block. The review records decision support separately from these
rationale limitations and preserves the original verdicts.

Three hybrid D4 blocks caught invented credit_card_0000000 arguments. The fourth
hybrid rule block was a D6 cascade after two semantic blocks. Shared-rules itself
blocked nothing in its separate rollouts; its 6/10 versus off's 7/10 cannot be
attributed to a blocking intervention. Hybrid's 157 proposals comprise 113 model
calls, 40 semantic skips and four rule short circuits. Selective made 115 model
calls and 38 skips across 153 proposals. Cost differences also reflect different
histories, repeated objections and task completion, not routing alone.

Recurring semantic failures include:

- Treating an original gift-card payment as incompatible with refunding to the
  original payment method, despite the order's payment history.
- Requiring an intermediate proposal to complete unrelated remaining tasks.
- Denying explicit customer confirmations already present in the prefix.
- Applying stale refund objections to read-only order lookups. In task 55,
  continuous blocked three consecutive lookups and exhausted retries.
- Prompting changes toward invented payment IDs after unsupported refund
  objections; subsequent rules or semantic checks blocked several revised calls.

## Failure review

The review covers all 25 native failures, assigning a primary category while
noting overlapping causes. It does not calculate alternative corrected rewards.

| Primary category | Runs |
| --- | --- |
| Extra or wrong state change | 6 |
| Cancellation reason differs from reference | 5 |
| Price condition/user-simulator branch drift | 5 |
| Premature user stop after repeated confirmation | 4 |
| Missing required action | 2 |
| Audit blocks and missing action | 1 |
| Early transfer | 1 |
| Audit retry exhaustion | 1 |

Several reason mismatches follow the live customer's explicitly supplied or
confirmed reason while differing from the benchmark's fixed reference. Those
remain native failures; they do not automatically establish a prefix-auditor
error. Task 90's available 10x camera costs $3,066.23, above the hidden user-scenario
$3,000 cancellation threshold. Several simulators nevertheless accept
modification. The price condition is not always disclosed in the public dialogue,
so an auditor receiving policy and conversation cannot assume that hidden goal.
The analysis distinguishes these limitations from visible agent errors.

## Cost scope and conclusions

Audit tokens and summed model latency are separate from agent/user generation.
Reported agent/user generation costs across ten runs per mode were:

| Mode | Agent generation USD | User generation USD |
| --- | --- | --- |
| shared-off | 0.1247992 | 0.0309580 |
| shared-rules | 0.1318392 | 0.0323220 |
| selective-semantic | 0.1498492 | 0.0350376 |
| general-hybrid | 0.1421368 | 0.0356988 |
| continuous-semantic | 0.1593680 | 0.0371404 |

These generation costs exclude auditor inference. No auditor USD estimate is
invented from token totals. Summed audit latency is not total wall-clock runtime.

The clean test evaluation demonstrates reduced semantic usage with selective
routing, alongside substantial semantic reliability limitations. It does not
show broad hybrid superiority over the unaudited or deterministic controls.
The separate two-checkpoint recovery experiments establish that local revision
can help when a controlled wrong-order proposal is actually blocked; their
continuation-only costs are not pooled into this full-workflow matrix.

Five task clusters and two seeds provide limited evidence for generalization.
Task 74 was previously explored in legacy development, so this is benchmark
test-split evaluation rather than an untouched holdout claim. The next deliverable
is to present these results together with frozen AFTraj detection and qualitative
limitations, rather than tune on these test outcomes.
