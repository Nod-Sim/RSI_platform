# Spec Kit Extension: `rsi-ab` (Behavioral A/B Verification)

Adds traffic-grounded simulated A/B testing directly into [GitHub Spec Kit](https://github.com/github/spec-kit) workflows so product and engineering teams can **behaviorally verify UI changes before shipping to real users**.

## What It Does

Standard Spec-Driven Development checks whether a feature compiles and passes unit tests. `rsi-ab` adds a **behavioral convergence gate**:

1. **`/speckit.rsi-ab.init`** — Reads your active feature spec (or change summary) and generates `.specify/experiments/<slug>/hypothesis.md` + a validated `experiment.yaml`.
2. **`/speckit.rsi-ab.run`** — Runs paired Control vs. Treatment live-browser simulations via `rsi-ab` (Claude Agent SDK OAuth, Google ADK, LiteLLM, or zero-cost Mock).
3. **`/speckit.rsi-ab.gate`** — Runs `rsi-ab gate`, reports Shopify SimGym metrics (`ΔA2C`, `Bayesian P(B > A)`, `Between-Trial Sign Agreement & r`, `Goal Reached / Timeout / Loop`, `URL Revisit Share`, plus `Sign Alignment %` and `Pearson r` when human history is provided), extracts UX issues from discordant shopper traces, and emits a structured verdict (`ship | iterate | rollback | underpowered | error`) for `/speckit-converge`.

## Hooks Included

- **`after_implement` (optional):** Offers to scaffold a paired A/B simulation right after `/speckit-implement`.
- **`before_converge` (optional):** Offers to run the behavioral convergence gate before `/speckit-converge` closes the feature.

## Installation

From any Spec Kit project:

```bash
# Local / dev install from a clone of RSI_platform
specify extension add --dev /path/to/RSI_platform/extensions/rsi-ab
```

Ensure `rsi-ab` is installed in the project environment:

```bash
pip install -e /path/to/RSI_platform
```
