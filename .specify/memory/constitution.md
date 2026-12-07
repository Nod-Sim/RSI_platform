# RSI Platform (`rsi-ab`) Constitution

## Core Principles

### I. Config-Driven Architecture (NON-NEGOTIABLE)
Every pipeline stage—session segmentation (`kmeans`, `gmm`, `agglomerative`, `rules`), persona construction (`traffic_grounded`, `cold_start`, `byop`), live-browser simulation (`structured_loop`, `claude_sdk`, `google_adk`), LLM/OAuth provider selection, and statistical evaluation—MUST be driven by a validated Pydantic `ExperimentConfig` YAML file. No store names, localhost ports, model identifiers, or feature flags may be hardcoded inside runner or pipeline modules.

### II. Scientific Fidelity & Transparent Paper Gaps
`rsi-ab` implements both Shopify SimGym papers (`arXiv:2602.01443` Feb 2026 and `arXiv:2605.19219` May 2026; summarized in `docs/simgym_papers_summary.md`).
- Paper-specified mechanisms (z-scored session clustering, 5D buyer archetypes, full episodic memory, paired control/treatment runs, trial averaging, bootstrap CIs) MUST remain faithful to the published protocols.
- Any design choice left unspecified by the papers (e.g., step budgets, keyword lexicons, normalization formulas, cold-start priors) MUST be explicitly documented and configurable rather than silently baked into code.

### III. Ground-Truth Measurement Integrity (NON-NEGOTIABLE)
Add-to-cart (A2C) and checkout outcomes MUST be measured strictly from verified live-browser network requests (`POST` cart endpoints returning HTTP `< 400`) and URL transitions—never from an LLM's self-reported text or tool arguments. Every paired comparison drops errored sessions together with their paired arm so execution failures are never miscounted as non-conversions.

### IV. Uniform Browser Guardrails Across All Runners
Every live-browser runner (`structured_loop`, `claude_sdk`, `google_adk`, and any future adapter) MUST enforce:
- `LoopGuard` repeated-action detection (excluding legitimate page scrolling),
- explicit `max_steps` and `time_limit_s` bounds,
- hard checkout boundaries (no personal, shipping, or payment details entered),
- fresh isolated browser contexts per session, and
- resumable JSONL output (`sessions.jsonl`) conforming to the shared `SessionRecord` schema.

### V. Provider-Agnostic & OAuth-Friendly Design
Core orchestration and evaluation MUST stay decoupled from any single LLM vendor or agent SDK.
- Structured stages and the SimGym loop run through the `LLMProvider` protocol (`litellm`, `google_genai`, `gemini_cli`, `mock`).
- Agent SDKs (`claude-agent-sdk`, `google-adk`) live as isolated optional extras that support OAuth / subscription logins (`oauth_subscription` / `vertex_adc`) without accidentally billing API keys.

### VI. Zero-Cost Verification & Test Discipline
Every new feature, segmenter, runner, or evaluation metric MUST ship with automated tests runnable at `$0` using `MockLLMProvider` and the built-in `DemoStorePair`. Changes MUST pass `ruff check src tests` with zero errors and `pytest` before merging.

### VII. E-Commerce Focus & Simplicity (YAGNI)
Keep scope focused on e-commerce A/B experimentation and ShopGym-compatible storefronts. Do not add speculative abstractions, multi-domain frameworks, or unverified background scripts without a written spec first.

## Open-Source & Data Licensing Guardrails

- **Strict License Firewall (NON-NEGOTIABLE):** This repository is MIT-licensed open source. Private or restricted third-party research datasets—including GoodUI/WiserUI pairs, Coveo SIGIR eCom 2021 session files, and raw Amazon/Open E-Commerce dumps—MUST NEVER be committed, embedded in tests, or referenced by hardcoded machine paths inside `RSI_platform`.
- **GitHub Pages Safety:** `index.md` and `_config.yml` serve the live research site at `https://nod-sim.github.io/RSI_platform/`. Any new top-level non-site directory MUST be added to `_config.yml`'s `exclude:` list.
- **Credential Hygiene:** API keys, `.env` files, and local agent auth/token caches (`.claude/settings.local.json`, `.gemini/oauth_creds.json`) MUST stay git-ignored.

## Development Workflow & Quality Gates

1. **Specify before coding:** New features start with `/speckit-specify` → `/speckit-plan` → `/speckit-tasks` → `/speckit-implement` → `/speckit-converge`.
2. **Bug fixes:** Non-trivial runtime, storefront, or statistical bugs use `/speckit-bug-assess` → `/speckit-bug-fix` → `/speckit-bug-test`.
3. **Required local checks before every commit:**
   - `ruff check src tests` (0 errors)
   - `pytest` (all unit & integration tests pass)
   - `rsi-ab validate configs/*.yaml` (all shipped example configs validate cleanly)

## Governance

This constitution supersedes ad-hoc conventions across all coding agents (Claude Code, Antigravity, Gemini CLI) working in `RSI_platform`. Amendments require an explicit update to this file with an incremented version number and rationale.

**Version**: 1.0.0 | **Ratified**: 2026-12-07 | **Last Amended**: 2026-12-07
