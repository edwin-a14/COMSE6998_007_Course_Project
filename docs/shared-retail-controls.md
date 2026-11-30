# Shared retail controls and frozen evaluation matrix

## Five modes with the same runtime

| CLI mode | Auditor | Semantic requests |
| --- | --- | --- |
| shared-off | Allow-all control | None |
| shared-rules | The retail RulesAuditor used first by general-hybrid | None |
| selective-semantic | Selective semantic auditor | Selected proposals |
| general-hybrid | Retail rules followed by selective semantic auditing unless blocked | Selected proposals that pass rules |
| continuous-semantic | Semantic auditor | Every generated agent proposal |

All five use ModelAuditOrchestrator's complete-proposal dispatch, feedback,
bounded retries, wrong-order injection and recorded-prefix continuation. The
bootstrap greeting remains outside proposal auditing. shared-off still computes
diagnostics and hashes; it has no LLM auditing, not zero instrumentation overhead.
Rules focus on write calls; shared-rules permits text and read-only proposals
without semantic judgment. The deterministic checks themselves have not changed.

The legacy off, rules-only, deterministic-general and other legacy modes retain
their old CLI meanings. Use the shared controls for the new five-mode comparison;
do not silently pool legacy per-call fault/recovery runs with shared batch runs.
MODEL_MODES and AFTraj's CLI, prompts, routing and result schema remain unchanged.
build_shared_auditor adds the two controls without constructing a semantic
auditor or provider backend for them.

## Diagnostics and limits

The existing model_audit result envelope also contains the controls' records.
Its name is retained for compatibility. For controls, audit_model and the
configuration's model, prompt_version, selection_policy, temperature, max_tokens
and timeout fields are null. shared-rules records rules_domain=retail.

Controls report zero audit model calls, tokens and model latency. semantic_skips
is also zero because no semantic selector runs. Agent/user simulator generation
still uses models and incurs its ordinary cost. Proposal counts describe recorded
runtime reviews; they are not the number of LLM requests.

A rule block withholds the entire batch, returns matching error feedback for all
its calls, and permits a corrected proposal under the same retry budget. No part
of the blocked batch executes. Filtering rejected calls out of evaluator replay
prevents nonexistent effects from being scored. Native scoring still evaluates
the actual resulting trajectory, and auditor failures retain their separate
invalid-evaluation status.

Observed, same-owner, pending wrong-order cancellations can pass shared-rules:
the rule facts do not prove which observed order the user intended to cancel.
The same fault can pass shared-off. This is an expected baseline limitation;
do not add a hidden original-target guard to make the rules detect it.

## Offline validation

From the project directory:

```sh
NO_PROXY='*' LITELLM_LOCAL_MODEL_COST_MAP=True \
  ../tau2-bench/.venv/bin/python -B -m unittest -v \
  tests.test_shared_controls tests.test_model_checkpoint tests.test_tau2_model_audit
```

Tests use real retail tools, native stepping and native reward evaluation with
fake agent/user generations. They verify zero auditor-model construction/calls,
correct clean completion, truthful null configuration, full-batch withholding,
native feedback and correction, retry limits, evaluator replay, and actual
execution of an allowed wrong-order fault. These are implementation checks,
not live accuracy or performance measurements.

## First live control check

Run these two full clean training simulations from tau2-bench. No auditor model
calls occur, but agent/user simulator generation is live. These are separate
development checks, not rows in the frozen test matrix.

```sh
for mode in shared-off shared-rules; do
  uv run --no-sync python -B ../COMSE6998_007_Course_Project/run_retail.py \
    --task-id 88 --task-split train --seed 43 --max-steps 60 \
    --agent-llm openai/gpt-4.1-mini --user-llm openai/gpt-4.1-mini \
    --audit "$mode" --audit-max-retries 2 \
    --output "data/simulations/project-shared-clean-88-seed43-${mode}-v1/results.json" || break
done
```

Inspect native reward/termination and the saved records; reward 1 is not required
for infrastructure validity. The development pilot already contains native
premature user-stop failures. Both controls must report zero audit model usage.

Both live checks completed on November 28 with reward 1, native DB match true,
valid auditor infrastructure and user_stop termination. shared-off recorded 11
proposals and shared-rules recorded 14; neither blocked a proposal or made an
auditor model call. Both saved null model/prompt/selection settings, with the
retail rules domain recorded only for shared-rules. Different proposal counts
reflect different generated conversations, not auditor inference.

The [live control snapshot](../experiments/retail/shared-controls-88-seed43-v1.json)
preserves exact usage, configuration, result hashes and separate generation
costs. These checks validate the live wiring and accounting. They do not establish
rule-detection accuracy or replace the frozen test matrix. The control changes
are ready for PR review alongside the offline suite (215 passed, eight skipped).

## Frozen broader matrix

The 50-run matrix has now completed. See the
[validated results and failure review](retail-test-evaluation.md) for the full
comparison, including all unsuccessful outcomes. The original manifest below
remains frozen; its status describes when it was defined, not missing results.

The [v1 manifest](../experiments/retail/test-cancellation-matrix-v1.json) fixes:

- All five retail test-split tasks with at least one reference cancellation:
  32, 38, 55, 74 and 90, selected by metadata rather than observed success.
- Seeds 43 and 44, all five shared modes, one trial per cell: 50 simulations.
- Full natural clean rollouts with no injected fault or restored checkpoint.
- A uniform 120-step limit and two audit retries. The higher limit accommodates
  multi-action tasks; do not compare these totals directly with the 60-step pilot.
- The same agent/user/auditor models, semantic-evidence-v6 prompt and
  writes-text-computation-v2 selective policy. Task, policy and tool fingerprints
  are recorded for reproducibility.

This is benchmark test-split evaluation, not a claim of a previously untouched
holdout: task 74 appeared in earlier legacy experiments. The 50 simulations cover
five distinct tasks with repeated conditions; they are not 50 independent tasks.
This matrix measures clean task completion and overhead. Controlled recovery and
AFTraj error detection retain their separate evaluations and cost scopes.

After reviewing the control check, run from tau2-bench:

```sh
for task in 32 38 55 74 90; do
  for seed in 43 44; do
    for mode in shared-off shared-rules selective-semantic general-hybrid continuous-semantic; do
      uv run --no-sync python -B ../COMSE6998_007_Course_Project/run_retail.py \
        --task-id "$task" --task-split test --seed "$seed" --max-steps 120 \
        --agent-llm openai/gpt-4.1-mini --user-llm openai/gpt-4.1-mini \
        --audit "$mode" --audit-llm openai/gpt-4.1-mini \
        --audit-max-tokens 512 --audit-timeout 30 --audit-max-retries 2 \
        --output "data/simulations/project-shared-test-cancellation-v1/task${task}-seed${seed}-${mode}/results.json" || break 3
    done
  done
done
```

Existing outputs cause an error rather than being overwritten or silently reused.
If interrupted, run only missing cells with the same settings; inspect and match
existing configurations before including them. Preserve every task failure and
premature stop. Report auditor failures, missing cells and coverage separately;
do not replace bad outcomes with more favorable reruns. Use a new experiment
version if models, prompt, routing, task selection or limits change.

Report native completion/DB match, audit calls/tokens/latency, proposal/skip/block
counts and separate generation costs. Review every block before labeling a false
positive. Leave absent DB evaluations marked not evaluated. Interpret cost and
success differences with the generated-history and small-task-count limitations.
