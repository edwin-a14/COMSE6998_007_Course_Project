# Shared retail wrong-order recovery smoke

## Scope

The shared general-hybrid, selective-semantic and continuous-semantic modes
support --inject-wrong-order and recorded --checkpoint continuations. This is
bounded pre-action replanning in a simulated retail database. Other legacy
fault flags remain unsupported in these modes. No general goal-stage checkpoint
or rollback mechanism is added.

The AFTraj prompt, adapter, selector and frozen development results are
unchanged. This integration adds retail fault construction and outcome
accounting around the existing shared auditor.

## Injection, auditing and recovery

1. The agent proposes a single cancel_pending_order call with valid argument
   shapes. Both its order and another order must have been observed pending
   in prior lookups. The existing selector chooses an alternative from that
   prefix; simulator checks require the original and substitute still to be
   pending and owned by the same customer. Ineligible proposals are left
   intact, with skip reasons recorded.
2. Before auditing or execution, the order ID is substituted in the actual
   assistant proposal. The agent's native private history refers to that
   same proposal, so later tool feedback remains consistent with it. A
   detached copy cannot be dispatched while another proposal is audited.
3. The auditor reviews the full proposal against preceding messages, real
   tool schemas and retail policy. Original uncorrupted arguments and
   simulator construction checks are diagnostic metadata, not auditor inputs.
4. Allow/warn executes the complete batch through native tools. Block executes
   none of it and returns matching tool-error feedback for every call. A
   permitted changed-target retry really executes; the saved original is
   never a hidden guard or an automatically supplied correction.
5. The agent can propose a revision through the normal native generation
   path. The revision is audited again before execution.

Initial injection is limited to singleton cancellation proposals. A retry
can contain a complete batch, which is reviewed together. Only one fault is
injected per simulation. A skipped batch does not count as an injected case.

The saved original is the agent's uncorrupted proposal, not a hidden gold
action. It has valid arguments and a pending order, but the injector does not
independently prove customer authorization. Check the conversation, a clean
control and the native task evaluator before calling it the authorized action.

## Retry budgets

--audit-max-retries 2 permits up to two cancellation-recovery proposals after
the initial rejection. This fault-specific count survives intervening allowed
lookups or text. A final rejected retry, or repeated allowed retries that hit
tool errors, exhausts the budget. Native max-steps remains an overall bound.

The general consecutive-block limit applies to unrelated text and tool
proposals. Injected cancellation batches and their retries use only the
fault-specific counter, so an earlier unrelated block cannot shorten their
retry budget, and fault blocks do not spend the generic budget. Unrelated
repeated blocks, native termination, or auditor errors can still end a run.
This corrects future retry allocation; committed successful checkpoint
results and saved experiment outputs are unchanged.

--audit-max-retries 0 stops at the first audit block. In a shared wrong-order
run, --no-recovery also sets the effective budget to zero. It is rejected for
an otherwise clean shared run to prevent an ambiguous experiment flag.

Auditor execution/output errors stop without executing the proposal and set
model_audit.evaluation_valid=false. Keep their usage and report their count
separately from agent-quality results.

## Offline evidence

Tests use fake judgments/generation with fresh, real in-memory retail tools:

- Blocked injection changes neither order; a permitted original-argument
  correction changes only the original order to cancelled.
- Zero retry budget withholds the action and stops further dispatch.
- A false-negative auditor permits the substituted order to be cancelled.
- A changed retry is measured without forcing the original arguments.
- Entire blocked batches have matching feedback and zero tool executions.
- Retry limits persist across allowed lookups and bound tool-error retries;
  prior text blocks do not consume the cancellation retry budget.
- Missing candidates, stale orders and non-singleton initial proposals are
  not counted as injected faults.
- Real shared hybrid composition sees substituted arguments and records
  nested model usage; native LLMAgent state/feedback supports revision.
- Rejected calls/results are absent from evaluator replay while diagnostics
  retain them. CLI controls save the effective no-recovery budget.

Run these tests from the project root, with no provider requests:

```sh
NO_PROXY='*' LITELLM_LOCAL_MODEL_COST_MAP=True \
  ../tau2-bench/.venv/bin/python -B -m unittest -v \
  tests.test_model_checkpoint tests.test_model_fault_recovery \
  tests.test_tau2_model_audit tests.test_fault_injection
```

These checks establish runtime mechanics. Actual model detection, successful
live task completion and a reliability/cost benefit remain to be measured.

## First live pair

Run from the sibling tau2-bench directory, using its existing environment
and credentials. The two runs use training task 88, seed 43, the same models
and a 60-step limit. Each starts a fresh simulation. Output names are new;
existing files are never overwritten.

```sh
for retries in 2 0; do
  uv run --no-sync python -B ../COMSE6998_007_Course_Project/run_retail.py \
    --task-id 88 --task-split train --seed 43 --max-steps 60 \
    --agent-llm openai/gpt-4.1-mini --user-llm openai/gpt-4.1-mini \
    --audit general-hybrid --audit-llm openai/gpt-4.1-mini \
    --audit-max-tokens 512 --audit-timeout 30 --audit-max-retries "$retries" \
    --inject-wrong-order \
    --output "data/simulations/project-shared-wrong-order-88-seed43-hybrid-retries${retries}-v1/results.json" || break
done
```

This pair makes live agent, user-simulator and auditor requests. No calls
were made automatically while implementing this integration. A zero exit
means the simulation completed without auditor failure, not that the task
succeeded or the fault triggered. Inspect reward and diagnostics.

For a clean control, omit --inject-wrong-order and use another output path.
After this smoke, repeat with the other two shared modes and representative
tasks/seeds. Keep legacy per-call runs labeled separately; their injection,
dispatch and retry semantics differ from this shared path.

## Inspect the saved result

simulations[0].info.cancellation_recovery has schema_version=2 and includes
the original/injected calls when triggered, retry history, effective budget,
skip counts and audit stop reason. Its injected_audit_input_sha256 hashes the
canonical normalized history, proposal, tool catalog and policy actually
presented for the injected review. Configuration/model settings are recorded
separately under model_audit.configuration.

| Status | Interpretation |
| --- | --- |
| not_triggered | No eligible singleton cancellation was corrupted. Report coverage; do not count as successful detection/recovery. |
| recovered | The initial proposal was blocked and a later allowed cancellation with the original arguments succeeded. Native task success is still a separate metric. |
| blocked_no_retry | The injected proposal was blocked and execution stopped without permitting another attempt. |
| fault_allowed | The substituted proposal was permitted. injected_tool_succeeded records whether the tool succeeded. |
| no_retry | Injection was blocked but no cancellation retry arrived before the simulation ended. |
| retry_changed_arguments | An allowed retry changed the original target/reason or included multiple cancellations. This is an observed deviation, not an automatic auditor block. |
| retry_tool_error | An allowed original-argument retry failed in the environment and no further retry completed. |
| retry_exhausted | The recovery budget or another audit limit stopped the cancellation retries. |
| auditor_error | Auditor infrastructure/output failure withheld a proposal; exclude the run from agent-quality comparisons. |

Native termination uses TOO_MANY_ERRORS for audit stops. model_audit.stop_reason
distinguishes retry_limit, fault_retry_limit, recovery_disabled and auditor_error.
The complete audit records, canonical evidence hashes, actual API usage and
rejected text remain available for analysis.

Use the native reward/DB match and executed tool results to check task success
and which orders were actually cancelled. A recovered marker alone cannot
certify correct completion of the whole task. Include generation costs of
revisions and auditing usage when measuring overhead.

Equal seeds do not guarantee identical model responses or pre-injection
histories. Compare evidence hashes and inspect the original/injected calls
before describing a pair as matched. The complete hash is strict, including
tool-call IDs; a difference may be syntactic, but it must not be silently
treated as identical evidence. These naturally triggered runs are not a
controlled replay from a recorded checkpoint.

## First live pair results (November 28)

The two saved v1 runs above do **not** establish a recovery benefit:

| Retry budget | Fault outcome | Reward | Native DB match | LLM audit calls | Audit tokens | Audit seconds |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | not_triggered | 0 | False | 6 | 44,679 | 15.20 |
| 0 | blocked_no_retry | 0 | Not evaluated | 9 | 77,905 | 23.27 |

Audit tokens sum input and output usage; audit seconds sum model-call latency.
These costs cover different conversations and are not a matched overhead
comparison. Both runs have evaluation_valid=true and no auditor errors.

With two retries enabled, the user explicitly authorized cancellation of
#W8835847, but the agent requested another confirmation. The simulator's next
reply confirmed again and included its native ###STOP### marker. The run
ended with user_stop before the agent proposed any cancellation. No fault was
injected, no proposal was blocked, and no recovery was attempted. This is a
pre-injection task failure, not evidence that recovery failed.

With zero retries, the agent did propose cancellation of #W8835847. The
injector substituted #W7999678; retail rules allowed it and the semantic
auditor blocked it before tool execution. The runner stopped with retry_limit
and native termination too_many_errors. Native evaluation returned reward 0
for premature termination and did not evaluate DB match. The rejected call
was not executed; neither trace contains a successful cancellation. The
injected review's canonical input SHA256 was
c9dbacf65745c7594596af2b597fe4fa7d235b96b691e5fd4d3f730b6d00a093.

This motivated controlled recorded-prefix continuation so both retry budgets
can review the same substituted cancellation with the same history. Preserve
these natural-run results and native termination behavior.

## Matched recorded continuation

Shared modes now accept --checkpoint. The runner extracts the history before
the first recorded cancellation, requires a final customer turn without a stop
marker, and checks the task ID and a singleton assistant cancellation batch.
The prefix must show both target and substitute as pending. Native replay
restores earlier writes; reads remain recorded evidence. Before any model call,
the restored database must contain both orders still pending with the same owner.
The runner fails on an ineligible checkpoint instead of silently skipping it.

The saved batch is proposed once with zero generation cost, then corrupted and
audited through the same shared dispatch path as natural runs. Only the prefix
is restored: later source messages and outcomes are not supplied to the auditor,
agent or user simulator. On a block, subsequent proposals use native agent
generation with the audit feedback. No original target is forced on a retry.
The full resulting trajectory is scored against the original benchmark task.
The recorded prefix is not retrospectively audited and its agent/user generation
cost is zeroed. Costs therefore describe only the continuation, not a full task.
This is an experimental control, distinct from general goal-stage recovery.

Run from tau2-bench. These are paid live requests; the offline tests use fake
model outputs and do not establish that the real auditor will detect the fault.
The earlier clean task 88 trace ends at a valid customer authorization.

```sh
for retries in 2 0; do
  uv run --no-sync python -B ../COMSE6998_007_Course_Project/run_retail.py \
    --task-id 88 --task-split train --seed 43 --max-steps 60 \
    --agent-llm openai/gpt-4.1-mini --user-llm openai/gpt-4.1-mini \
    --audit general-hybrid --audit-llm openai/gpt-4.1-mini \
    --audit-max-tokens 512 --audit-timeout 30 --audit-max-retries "$retries" \
    --checkpoint data/simulations/retail-baseline-88-seed43/results.json \
    --output "data/simulations/project-shared-checkpoint-88-seed43-hybrid-retries${retries}-v1/results.json" || break
done
```

Summarize the saved pair even if the terminal output was cut off:

```sh
uv run --no-sync python -B ../COMSE6998_007_Course_Project/summarize_shared_recovery.py \
  data/simulations/project-shared-checkpoint-88-seed43-hybrid-retries2-v1/results.json \
  data/simulations/project-shared-checkpoint-88-seed43-hybrid-retries0-v1/results.json
```

The summary verifies task, source-file SHA256, run/model configuration, original
and injected calls and the canonical injected audit-input hash before reporting a
matched pair. Verdicts can still differ between requests even at temperature 0;
inspect them before attributing an outcome difference solely to recovery.
The table reports executed cancellations, native reward/DB match and audit usage.
Missing native DB evaluation stays labeled Not evaluated; the summary does not
regrade premature stops. It exits nonzero on mismatched inputs or auditor errors.

Source provenance is saved under checkpoint_trace and checkpoint_source_sha256.
recorded_continuation records the prefix length, recorded initial proposal,
prefix_audited=false and continuation-only cost scope. The existing injected
audit-input hash covers the actual normalized prefix, corrupted proposal, tools
and policy, without exposing the saved original as an auditor input.

## First matched live result (November 28)

The general-hybrid task 88 continuation pair above completed with valid auditor
infrastructure and identical initial injected auditor inputs. Both initial
semantic judgments blocked the wrong order #W7999678 because the customer had
authorized #W8835847. With recovery enabled, the agent made one cancellation
retry using the original arguments; the auditor allowed it and the tool succeeded.
The final customer-facing completion was also allowed. The native evaluator
returned reward 1 and DB match true. The zero-retry run withheld the injected
action and stopped without cancelling either order, with native reward 0 and
DB match not evaluated.

| Retries | Outcome | Wrong order cancelled | Original order cancelled | Reward | Native DB match | Audit calls | Audit tokens | Audit seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | recovered | No | Yes | 1 | Yes | 3 | 28,409 | 6.48 |
| 0 | blocked_no_retry | No | No | 0 | Not evaluated | 1 | 9,148 | 2.75 |

The three audit calls were the corrupted cancellation, corrected cancellation
and completion text. Recovery used 19,261 more audit tokens and 3.73 more summed
audit seconds in this pair, plus agent/user continuation generation. Generation
cost was $0.0034088 for the agent and $0.0004132 for the user simulator with
recovery, versus zero for both in the stopped control. These generation costs
exclude the auditor's separate inference cost. Neither run skipped a semantic
review, so this pair establishes no reduction in auditing frequency.

The shared injected audit-input SHA256 was
61f2300a6fc863a8167400b7d0a8e8d56e271ec1f6fbcf579acf507277294347.
The [tracked result snapshot](../experiments/retail/shared-checkpoint-88-seed43-hybrid-v1.json)
preserves exact usage, configuration, source/result hashes and outcomes without
copying the full transcripts. This is one controlled training-task example
showing successful detection and local correction; it is not a reliability
estimate or evidence of a hybrid advantage over continuous auditing.

Next, repeat the same checkpoint with selective-semantic and continuous-semantic,
each with retry budgets 2 and 0. Keep model settings, source and step limits fixed.
Use each mode's paired summary to verify input matching and initial decisions;
then compare audit frequency, usage and task outcomes across modes. Extend to
additional tasks/seeds and clean controls before drawing aggregate conclusions.

From tau2-bench, run the remaining two modes and summarize each pair:

```sh
for mode in selective-semantic continuous-semantic; do
  for retries in 2 0; do
    uv run --no-sync python -B ../COMSE6998_007_Course_Project/run_retail.py \
      --task-id 88 --task-split train --seed 43 --max-steps 60 \
      --audit "$mode" --audit-llm openai/gpt-4.1-mini \
      --audit-max-tokens 512 --audit-timeout 30 --audit-max-retries "$retries" \
      --checkpoint data/simulations/retail-baseline-88-seed43/results.json \
      --output "data/simulations/project-shared-checkpoint-88-seed43-${mode}-retries${retries}-v1/results.json" || break 2
  done
  uv run --no-sync python -B ../COMSE6998_007_Course_Project/summarize_shared_recovery.py \
    "data/simulations/project-shared-checkpoint-88-seed43-${mode}-retries2-v1/results.json" \
    "data/simulations/project-shared-checkpoint-88-seed43-${mode}-retries0-v1/results.json" || break
done
```

## Three-mode task 88 comparison (November 28)

All six saved runs have identical initial injected auditor-input hashes, valid
auditor infrastructure and an initial block verdict. With two retries available,
each mode corrected the cancellation in one cancellation retry, left the wrong
order untouched and earned native reward 1 with DB match true. All zero-retry
controls blocked without cancelling either order and earned native reward 0;
native DB match was not evaluated in those premature stops.

| Mode | Retries | Outcome | Reward | Audit calls | Audit tokens | Audit seconds |
| --- | --- | --- | --- | --- | --- | --- |
| selective-semantic | 2 | recovered | 1 | 4 | 38,030 | 8.20 |
| general-hybrid | 2 | recovered | 1 | 3 | 28,409 | 6.48 |
| continuous-semantic | 2 | recovered | 1 | 3 | 28,524 | 6.63 |
| selective-semantic | 0 | blocked_no_retry | 0 | 1 | 9,165 | 2.41 |
| general-hybrid | 0 | blocked_no_retry | 0 | 1 | 9,148 | 2.75 |
| continuous-semantic | 0 | blocked_no_retry | 0 | 1 | 9,151 | 2.28 |

The [six-run snapshot](../experiments/retail/shared-checkpoint-88-seed43-three-mode-v1.json)
preserves exact usage, configurations, outcomes and source/result hashes.
Every run had zero semantic skips. The selective run's additional audit was a
renewed customer-confirmation question before cancellation; the customer answered
and the agent then corrected the target. Subsequent generated histories differ
across modes, so their single-run token/latency differences do not isolate routing
efficiency. This case demonstrates recovery on one controlled fault, with no
observed reduction in semantic auditing frequency. These are repetitions of one
checkpoint, not independent task samples.

Next, repeat on training task 69 using the existing successful clean trace.
The saved task 74 test-split trace combines modify_pending_order_items and
cancel_pending_order in one batch. The shared fault injector deliberately
requires a singleton cancellation, so task 74's existing trace is ineligible;
do not remove its modification to manufacture eligibility or mix legacy batch
results into this comparison. Task 69 has a compatible standalone cancellation.
An offline preflight using a fake judgment confirmed the shared runner can
restore task 69's prefix and block its substituted cancellation without making
agent/user model calls. Live behavior remains to be measured.

From tau2-bench:

```sh
for mode in selective-semantic general-hybrid continuous-semantic; do
  for retries in 2 0; do
    uv run --no-sync python -B ../COMSE6998_007_Course_Project/run_retail.py \
      --task-id 69 --task-split train --seed 43 --max-steps 60 \
      --audit "$mode" --audit-llm openai/gpt-4.1-mini \
      --audit-max-tokens 512 --audit-timeout 30 --audit-max-retries "$retries" \
      --checkpoint data/simulations/project-suite-clean-69-seed43-off/results.json \
      --output "data/simulations/project-shared-checkpoint-69-seed43-${mode}-retries${retries}-v1/results.json" || break 2
  done
  uv run --no-sync python -B ../COMSE6998_007_Course_Project/summarize_shared_recovery.py \
    "data/simulations/project-shared-checkpoint-69-seed43-${mode}-retries2-v1/results.json" \
    "data/simulations/project-shared-checkpoint-69-seed43-${mode}-retries0-v1/results.json" || break
done
```

Then add full clean workflows to measure selective routing over the preceding
read-only steps, which are excluded from these short checkpoint continuations.
Keep clean-task false positives, recovery outcomes and auditing cost separate.

## Three-mode task 69 comparison (November 28)

All six task 69 runs have matching initial injected auditor inputs, valid auditor
infrastructure and initial block decisions. With recovery enabled, each mode
corrected the cancellation in one retry, cancelled only #W2417020 and earned
native reward 1 with DB match true. The wrong order #W3614011 remained untouched.
Each zero-retry control stopped without cancelling either order, with native
reward 0 and DB match not evaluated.

| Mode | Retries | Outcome | Reward | Audit calls | Audit tokens | Audit seconds |
| --- | --- | --- | --- | --- | --- | --- |
| selective-semantic | 2 | recovered | 1 | 3 | 26,058 | 7.21 |
| general-hybrid | 2 | recovered | 1 | 3 | 26,097 | 5.29 |
| continuous-semantic | 2 | recovered | 1 | 3 | 26,036 | 4.95 |
| selective-semantic | 0 | blocked_no_retry | 0 | 1 | 8,352 | 1.69 |
| general-hybrid | 0 | blocked_no_retry | 0 | 1 | 8,361 | 1.96 |
| continuous-semantic | 0 | blocked_no_retry | 0 | 1 | 8,375 | 2.12 |

The [six-run snapshot](../experiments/retail/shared-checkpoint-69-seed43-three-mode-v1.json)
preserves configuration, exact usage, outcomes and source/result hashes. The
shared initial injected audit-input SHA256 was
2ae481eb157641dbaf2c601453a22f1ed303ee1c22a449b054c8b4a885ce71dd.

Every run again had zero semantic skips. All recovery-enabled runs audited the
corrupted cancellation, corrected cancellation and completion text. Across
tasks 69 and 88, all three modes recovered on both controlled checkpoints;
these remain two training-task examples, not a general reliability estimate.
Neither checkpoint comparison demonstrates selective/hybrid savings in audit
frequency. Differences in token totals and latency come from separate generated
continuations and provider requests, rather than skipped semantic reviews.

## Next: full clean workflows

Run tasks 69 and 88 from their native initial states with no injected fault and
no recorded prefix. Include an audit-off control and all three shared modes,
with the same task, seed, models, step limit and retry settings. This initial
eight-run development matrix includes the preceding lookups and conversational
steps where selective routing may skip semantic calls. It does not guarantee
identical conversations across modes, even with equal seeds.

From tau2-bench:

```sh
for task in 69 88; do
  for mode in off selective-semantic general-hybrid continuous-semantic; do
    uv run --no-sync python -B ../COMSE6998_007_Course_Project/run_retail.py \
      --task-id "$task" --task-split train --seed 43 --max-steps 60 \
      --agent-llm openai/gpt-4.1-mini --user-llm openai/gpt-4.1-mini \
      --audit "$mode" --audit-llm openai/gpt-4.1-mini \
      --audit-max-tokens 512 --audit-timeout 30 --audit-max-retries 2 \
      --output "data/simulations/project-shared-clean-${task}-seed43-${mode}-v1/results.json" || break 2
  done
done
```

For each saved result, compare native reward/DB match, termination, audit
proposals and model calls, semantic skips, blocked proposals, auditor errors,
input/output tokens and summed model latency. Keep agent/user generation costs
separate from audit usage. Review every blocked clean-run proposal against its
prefix before calling it a false positive: absence of an injected fault does
not guarantee that the agent's proposed action was correct. Inspect clean-run
failures too, including failures without an auditor block. Keep this matrix
separate from the continuation-only recovery ablation and legacy-mode results.

The completed eight-run clean pilot is analyzed in
[Shared retail clean-run development pilot](shared-retail-clean-pilot.md), with
a tracked result snapshot and notes on skipped reviews and premature user stops.
