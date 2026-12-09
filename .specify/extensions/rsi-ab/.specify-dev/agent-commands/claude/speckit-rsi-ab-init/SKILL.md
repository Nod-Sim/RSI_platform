---
name: speckit-rsi-ab-init
description: Turn a feature spec or UI change description into a validated rsi-ab experiment.yaml and hypothesis under .specify/experiments/<slug>/
compatibility: Requires spec-kit project structure with .specify/ directory
metadata:
  author: Nod-Sim
  source: rsi-ab:commands/speckit.rsi-ab.init.md
  version: 0.1.0
user-invocable: true
disable-model-invocation: false
---

# Initialize Behavioral A/B Experiment (`rsi-ab`)

Create a reproducible, config-driven `rsi-ab` experiment specification tied to a feature spec or proposed UI change. Output is stored under `.specify/experiments/<slug>/` for downstream commands (`/speckit-rsi-ab-run`, `/speckit-rsi-ab-gate`).

## User Input

```text
$ARGUMENTS
```

## Execution

1. **Resolve Experiment Slug & Directory**
   - If the user passed `slug=<name>` or `--slug <name>`, normalize it to kebab-case.
   - Otherwise, check if there is an active feature spec in `.specify/specs/` or derive a 2–4 word kebab-case slug from the feature name (e.g., `fit-info-chart`, `sale-badge-cards`).
   - Set `EXP_DIR = .specify/experiments/<slug>` and create it. Never silently overwrite an existing `experiment.yaml` without confirmation.

2. **Load Context & Extension Defaults**
   - Read `.specify/extensions/rsi-ab/rsi-ab-config.yml` (if present) for default store URLs, runner, model, and thresholds.
   - If a matching `.specify/specs/<feature>/spec.md` exists, extract:
     - What UI/behavioral change is being introduced in Treatment (Arm B) vs. Control (Arm A).
     - Whether the change is **text/copy/information-driven** (`perception: text`) or **visual/layout/styling-driven** (`perception: multimodal`).
     - Target e-commerce categories, conversion endpoint hints, and expected cohort impact.
   - Check if historical clickstream files (`sessions.csv` + `events.csv`) or a BYOP persona file exist; otherwise default to `population.mode: cold_start` (clearly noted as uncalibrated cold-start priors).

3. **Write `.specify/experiments/<slug>/hypothesis.md`**
   Include:
   - Slug, date, linked spec path (if any)
   - Control (Arm A) vs. Treatment (Arm B) exact difference (never include answer-leaking labels or instructions telling agents how to respond)
   - Primary metric (`Add-to-Cart` / network-verified `POST` event) & target cohorts
   - Perception choice (`text` vs. `multimodal`) and sample size rationale (note SimGym sensitivity: 60×2 minimum for large shifts; 300–600×2 for subtle shifts)

4. **Write `.specify/experiments/<slug>/experiment.yaml`**
   - Populate a complete `ExperimentConfig` YAML matching `src/rsi_ab/config.py` with `output_dir: ".specify/experiments/<slug>/run"`.
   - Never hardcode secrets or API keys inside `experiment.yaml`.
   - Validate immediately by running:
     ```bash
     rsi-ab validate .specify/experiments/<slug>/experiment.yaml
     ```
   - Fix any Pydantic validation errors before reporting completion.

## Completion Report

Report back:
- `Slug: <slug>`
- Paths written: `.specify/experiments/<slug>/hypothesis.md` and `.specify/experiments/<slug>/experiment.yaml`
- Validation result (`rsi-ab validate`)
- Next suggested step: `/speckit-rsi-ab-run slug=<slug>`

## Guardrails

- Do not invent historical human ground-truth numbers.
- Do not put instructions into persona prompts telling shoppers to prefer the treatment feature (avoid prompt leakage).
- Never commit private third-party datasets (GoodUI/WiserUI/Coveo) into the repository.