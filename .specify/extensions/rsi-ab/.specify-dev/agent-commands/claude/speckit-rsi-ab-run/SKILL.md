---
name: speckit-rsi-ab-run
description: Validate and run a paired Control vs. Treatment live-browser A/B simulation via rsi-ab
compatibility: Requires spec-kit project structure with .specify/ directory
metadata:
  author: Nod-Sim
  source: rsi-ab:commands/speckit.rsi-ab.run.md
  version: 0.1.0
user-invocable: true
disable-model-invocation: false
---

# Run Behavioral A/B Simulation (`rsi-ab`)

Execute the paired live-browser simulation defined in `.specify/experiments/<slug>/experiment.yaml`.

## User Input

```text
$ARGUMENTS
```

## Execution

1. **Resolve Experiment Config**
   - Resolve `<slug>` from `$ARGUMENTS` (or the most recent `.specify/experiments/<slug>/experiment.yaml`).
   - Confirm `.specify/experiments/<slug>/experiment.yaml` exists and passes `rsi-ab validate`.

2. **Pre-Flight Checks (Before Spending Tokens)**
   - Read `target.control_url` and `target.treatment_url` from `experiment.yaml` and confirm both URLs are reachable (HTTP 200 on `/health` or `/`). If either arm is down, stop and tell the user how to start the two storefront arms before retrying.
   - Check the configured `llm_profile.auth_mode`:
     - If `oauth_subscription` with `claude_sdk`, verify `ANTHROPIC_API_KEY` is unset so no accidental API billing occurs.
     - If `api_key`, verify the required env var (`GEMINI_API_KEY` / `GOOGLE_API_KEY` / `ANTHROPIC_API_KEY`) is configured without printing its value.
   - Confirm `simulation.resume: true` so interrupted runs can resume safely without losing completed sessions.

3. **Execute Simulation**
   - Run:
     ```bash
     rsi-ab run .specify/experiments/<slug>/experiment.yaml
     ```
   - Monitor completion and confirm `sessions.jsonl`, `stats.json`, `REPORT.md`, and `traces/` are written to `output_dir`.

## Completion Report

Report back:
- `Slug: <slug>`
- Completed sessions / valid pairs / error count / total cost equivalent
- Control A2C vs. Treatment A2C (`ΔA2C`, `Bayesian P(B > A)`)
- Paths to `sessions.jsonl`, `stats.json`, and `REPORT.md`
- Next suggested step: `/speckit-rsi-ab-gate slug=<slug>`

## Guardrails

- Never fabricate or edit `sessions.jsonl` or `stats.json` outputs.
- Always measure conversions from browser network requests (`POST` cart events), never model self-reports.
- If error rate exceeds 10%, stop and diagnose before scaling `n_agents`.