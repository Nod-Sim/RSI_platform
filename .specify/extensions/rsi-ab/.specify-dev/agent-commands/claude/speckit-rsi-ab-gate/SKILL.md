---
name: speckit-rsi-ab-gate
description: Compute SimGym metrics and emit a ship/iterate/rollback/underpowered behavioral convergence gate from shopper traces
compatibility: Requires spec-kit project structure with .specify/ directory
metadata:
  author: Nod-Sim
  source: rsi-ab:commands/speckit.rsi-ab.gate.md
  version: 0.1.0
user-invocable: true
disable-model-invocation: false
---

# Behavioral Convergence Gate (`rsi-ab`)

Score a completed simulated A/B run in Shopify SimGym metrics, inspect discordant shopper traces for UX issues, and write `.specify/experiments/<slug>/gate.md` so `/speckit-converge` (or `/speckit-assess-decide`) has an evidence-backed go/iterate/rollback decision.

## User Input

```text
$ARGUMENTS
```

## Execution

1. **Resolve Run Directory**
   - Resolve `<slug>` from `$ARGUMENTS` (or the latest directory under `.specify/experiments/`).
   - Locate `RUN_DIR` from `output_dir` in `.specify/experiments/<slug>/experiment.yaml` (default `.specify/experiments/<slug>/run`).
   - Confirm `RUN_DIR/sessions.jsonl` exists.

2. **Compute Deterministic Gate Metrics**
   - Run:
     ```bash
     rsi-ab gate "$RUN_DIR" --min-pairs 60 --md-out ".specify/experiments/<slug>/gate.md"
     ```
   - (If the user provided a real historical `--human-shifts <csv>` file, pass it through so `Sign Alignment %`, `Pearson r`, `Slope`, and `Bayesian Alignment Prob` are included.)

3. **Qualitative UX Audit of Discordant Traces**
   - Inspect the discordant shopper excerpts in the `rsi-ab gate` JSON output and open 3–5 raw trace JSONs under `RUN_DIR/traces/` where shoppers flipped between Control and Treatment.
   - Check two things:
     1. **Exposure check:** Did shoppers in Treatment actually encounter/notice the UI change? (A null result where nobody saw the element is different from a null where they saw and ignored it.)
     2. **UX bug detection:** Did shoppers hit broken layouts, contradictory specs/charts, dead links, or unexpected friction?
   - Append a concise `## Agent UX Findings & Next Tasks` section to `.specify/experiments/<slug>/gate.md` citing specific `agent_id` trace files—never invent quotes or counts.

4. **Actionable Spec Kit Handoff**
   Map the deterministic verdict to the next Spec Kit action:
   - **`ship`**: Behavioral evidence supports the treatment (95% CI > 0, `P(B > A) >= 0.95`). Proceed to `/speckit-converge` and validate with a real human A/B test.
   - **`iterate`**: No clear lift yet, or UX friction discovered in traces. Append concrete UI fixes to `.specify/specs/<feature>/tasks.md` (or open `/speckit-bug-assess` for any storefront bug) and re-run after fixing.
   - **`rollback`**: Treatment significantly hurt simulated A2C (95% CI < 0, `P(B > A) <= 0.05`). Do not ship; investigate traces and revise the spec.
   - **`underpowered`**: Too few valid pairs (`< min_pairs`) and CI crosses 0. Increase `n_agents` / `trials` in `experiment.yaml` and resume with `/speckit-rsi-ab-run`.
   - **`error`**: High error/timeout/loop rate. Fix runner or storefront reliability before trusting A/B numbers.

## Completion Report

Report back:
- `Slug: <slug>`
- **Verdict:** `ship | iterate | rollback | underpowered | error`
- Key SimGym metrics: `ΔA2C`, `95% CI`, `Bayesian P(B > A)`, `Between-Trial Sign Agreement & r`, `Goal Reached / Timeout / Loop / URL Revisit Share` (and `Sign Alignment %` / `Pearson r` if human ground truth was supplied)
- Top 1–3 UX findings grounded in trace files
- Path: `.specify/experiments/<slug>/gate.md`

## Guardrails

- Always state clearly that simulated shopper results screen and prioritize changes—real human experiments remain the final validation step.
- Never alter deterministic metrics computed by `rsi-ab gate`.