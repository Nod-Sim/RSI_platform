# RSI Platform (`rsi-ab`)

Config-driven, open-source e-commerce A/B testing harness powered by traffic-grounded live-browser AI agents—implementing both versions of Shopify's SimGym papers (`arXiv:2602.01443` Feb 2026 & `arXiv:2605.19219` May 2026) with pluggable statistical segmentation, **Claude Agent SDK**, **Google ADK (`google-adk`)**, **Gemini CLI OAuth**, and **LiteLLM**.

- **Research Write-Up (GitHub Pages):** [`index.md`](index.md) · https://nod-sim.github.io/RSI_platform/
- **SimGym Papers Reference:** [`docs/simgym_papers_summary.md`](docs/simgym_papers_summary.md)

---

## Architecture

```mermaid
flowchart TD
    CFG["YAML Experiment Config"] --> P1

    subgraph P1["Stages 1-6: Shopper Population"]
        M1["traffic_grounded: Sessions CSV -> Segmenter (k-means / GMM / Agglomerative / Rules)\n-> Category Extraction -> Intents (v1 Feb or v2 May) -> 5D Buyer Archetypes"]
        M2["cold_start: Zero-clickstream e-commerce priors"]
        M3["byop: Bring Your Own Personas JSON / JSONL"]
    end

    P1 -->|"population.json"| P2

    subgraph P2["Stage 7: Live-Browser A/B Simulation (Playwright)"]
        R1["structured_loop (SimGym Observe-Plan-Act + Episodic Memory)\nvia LiteLLM / Google GenAI / Gemini CLI OAuth / Mock"]
        R2["claude_sdk (Claude Agent SDK: OAuth Subscription or API Key)\n+ LoopGuard + Timeout + Multimodal Screenshots"]
        R3["google_adk (Google ADK: OAuth/Vertex ADC or Gemini API Key)\n+ LoopGuard + Timeout + Multimodal Screenshots"]
    end

    P2 -->|"sessions.jsonl (network-verified POST /cart A2C)"| P3

    subgraph P3["Stage 8: Evaluation & Reporting"]
        E1["Paired Single-Store A/B: McNemar, Bootstrap 95% CI, Bayesian P(B>A)"]
        E2["Multi-Shop Benchmark: Sign Alignment + CI, Pearson r + Fisher-z CI, Slope"]
        E3["Automated REPORT.md + Optional LLM Trace Synthesis"]
    end
```

---

## Quickstart

### 1. Install
```bash
# Core (Playwright + segmentation + personas + stats + built-in demo store)
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"
playwright install chromium

# Optional provider extras (install whichever you use)
uv pip install -e ".[claude-sdk]"   # Claude Agent SDK (OAuth subscription or API key)
uv pip install -e ".[google-adk]"   # Google ADK + google-genai (OAuth/ADC or Gemini API key)
uv pip install -e ".[litellm]"      # LiteLLM (Google Gemini, Anthropic Claude, etc.)
uv pip install -e ".[all]"          # Everything
```

### 2. Run a Free Zero-Cost End-to-End Demo (Built-In 2-Arm Store)
```bash
rsi-ab demo-run --agents 6 --out runs/demo_smoke
```
This spins up a local Control vs. Treatment e-commerce demo store, builds 6 personas, runs live Playwright sessions with `MockLLMProvider`, intercepts real `POST /cart/add` network requests, and writes `runs/demo_smoke/stats.json` and `runs/demo_smoke/REPORT.md`.

### 3. Run Any Config-Driven Experiment
```bash
rsi-ab validate configs/harbor_and_pine_google_adk.yaml
rsi-ab run      configs/harbor_and_pine_google_adk.yaml

# Or run individual stages:
rsi-ab ingest   configs/posthog_ab_example.yaml          # Stage 0: pull & pseudonymize events + human shifts
rsi-ab personas configs/simgym_v2_traffic_grounded.yaml  # Stages 1-6: segmentation + personas
rsi-ab simulate configs/simgym_v2_traffic_grounded.yaml  # Stage 7: live-browser A/B simulation
rsi-ab eval     configs/simgym_v2_traffic_grounded.yaml  # Stage 8: paired stats & calibration
```

---

## Analytics & Experimentation Connectors (Stage 0)

Connect existing product analytics and A/B platforms read-only to pull **pseudonymized pre-experiment events** (into `sessions.csv` + `events.csv`) and **historical human A/B outcomes** (into `human_shifts.csv` for Stage 8 Sign Alignment / Pearson *r* calibration):

| Platform (`connector.provider`) | Live API Support | Offline Export Support | Credentials Env Var |
|---|---|---|---|
| **PostHog** (`posthog`) | HogQL `/query/` + `/experiments/` | JSON, NDJSON, CSV | `POSTHOG_API_KEY` |
| **Amplitude** (`amplitude`) | Export API `/api/2/export` (`.zip` / `.json.gz`) | `.zip`, `.gz`, JSON, NDJSON | `AMPLITUDE_API_KEY`, `AMPLITUDE_SECRET_KEY` |
| **Mixpanel** (`mixpanel`) | Raw Export API `/api/2.0/export` (NDJSON) | JSON, NDJSON | `MIXPANEL_API_SECRET` |
| **Statsig** (`statsig`) | Console API `/console/v1/experiments` + Pulse results | JSON, NDJSON | `STATSIG_CONSOLE_KEY` |
| **Generic Export** (`file`) | Local files (Segment, GA4, warehouse dumps) | CSV, JSON, NDJSON | None |

All connectors strip direct PII keys (`email`, `ip`, `phone`, `name`), apply deterministic HMAC-SHA256 pseudonymization (`RSI_AB_PSEUDONYM_SALT`), enforce the pre-experiment causal window (`[start_date, end_date)`), and sessionize automatically. See [`configs/posthog_ab_example.yaml`](configs/posthog_ab_example.yaml) or run standalone:

```bash
POSTHOG_API_KEY=phx_... rsi-ab ingest --provider posthog --project-id 12345 --end-date 2026-02-01 --out data/ingested
```

---

## Supported Agent & LLM Backends (OAuth Subscriptions + APIs)

| Backend / Runner | Auth Modes Supported | Multimodal Vision | How to Configure |
|---|---|---|---|
| **Claude Agent SDK** (`runner: claude_sdk`) | `oauth_subscription` (Claude CLI login; blocks accidental API billing) or `api_key` (`ANTHROPIC_API_KEY`) | Yes (JPEG in MCP tool response) | [`configs/harbor_and_pine_claude_sdk.yaml`](configs/harbor_and_pine_claude_sdk.yaml) |
| **Google ADK** (`runner: google_adk`) | `vertex_adc` / `oauth_subscription` (`gcloud auth application-default login` + `GOOGLE_CLOUD_PROJECT`) or `api_key` (`GEMINI_API_KEY` / `GOOGLE_API_KEY`) | Yes (native `Part.from_bytes`) | [`configs/harbor_and_pine_google_adk.yaml`](configs/harbor_and_pine_google_adk.yaml) |
| **LiteLLM** (`runner: structured_loop`, `backend: litellm`) | Google (`GEMINI_API_KEY` / Vertex ADC), Anthropic (`ANTHROPIC_API_KEY`), or any LiteLLM provider | Yes | [`configs/harbor_and_pine_litellm.yaml`](configs/harbor_and_pine_litellm.yaml) |
| **Google GenAI** (`runner: structured_loop`, `backend: google_genai`) | `api_key` (`GEMINI_API_KEY`) or `vertex_adc` (`gcloud` OAuth) | Yes | [`configs/simgym_v2_traffic_grounded.yaml`](configs/simgym_v2_traffic_grounded.yaml) |
| **Gemini CLI OAuth** (`runner: structured_loop`, `backend: gemini_cli`) | `oauth_subscription` (`gemini` CLI Google account login, no API key) | Text-only | Set `backend: gemini_cli`, `auth_mode: oauth_subscription` |
| **Mock** (`backend: mock`) | None (free CI & plumbing tests) | Text/Mock | `rsi-ab demo-run` |

---

## Pluggable Pipeline Steps (All Config-Driven)

1. **Stage 1 — Session Segmentation (`population.segmentation`):**
   - `method`: `kmeans` (SimGym default, `k-means++`), `gmm` (Gaussian Mixture), `agglomerative` (Ward hierarchical), `rules` (funnel/depth rules).
   - `scaling`: `zscore`, `robust`, `log1p_zscore`, `none`.
   - `exclude_cohorts`: default `["immediate_bouncers"]` (matches SimGym v2).
2. **Stages 2–6 — Personas & Intents (`population.mode`):**
   - `traffic_grounded`: Full SimGym Stages 1–6 (`paper_version: v2_may` fixed purchase-decision guide, or `v1_feb` calibrated buy/browse split). Works with an LLM or deterministic `$0` keyword fallback.
   - `cold_start`: Zero-clickstream e-commerce shopper priors.
   - `byop`: Load any custom `agents.json` or `agents.jsonl`.
   - Supports SimGym ablations via `persona_mode`: `full`, `intent_only`, `shopping_intent_only`, `product_only`.
3. **Stage 7 — Live Browser Simulation (`simulation`):**
   - Real Playwright Chromium browser, fresh context per session, interleaved Control/Treatment execution, resumable `sessions.jsonl`.
   - Add-to-cart measured strictly from successful browser `POST` cart requests (Shopify, Storefront API, ShopGym, or custom `a2c_path_hints`/`a2c_body_hints`)—never from model self-report.
   - Guardrails enforced across **all** runners: `LoopGuard`, step budget (`max_steps`), wall-clock timeout (`time_limit_s`), and checkout stop boundary.
4. **Stage 8 — Statistical Evaluation (`evaluation`):**
   - `single_ab`: Paired McNemar exact test, 10,000-resample percentile bootstrap 95% CI, Bayesian `P(B > A)`, per-cohort breakdown, and `REPORT.md`.
   - `multi_shop`: SimGym v1/v2 benchmark validity against `human_shifts.csv` (sign alignment + bootstrap CI, Pearson *r* + Fisher-*z* CI, OLS slope, Bayesian alignment probability).

---

## Running Tests

```bash
pytest -q
```

## Spec Kit Extension (`extensions/rsi-ab`)

`rsi-ab` ships as an installable [GitHub Spec Kit](https://github.com/github/spec-kit) extension (`extensions/rsi-ab/`) that adds a **behavioral A/B verification gate** directly to Spec-Driven Development across Claude Code, Antigravity, Gemini CLI, Copilot, and Cursor:

```bash
specify extension add --dev ./extensions/rsi-ab
```

Commands added to your coding agent:
- **`/speckit.rsi-ab.init`** — Generates `.specify/experiments/<slug>/hypothesis.md` and a validated `experiment.yaml` from your feature spec.
- **`/speckit.rsi-ab.run`** — Runs paired Control vs. Treatment live-browser simulations via `rsi-ab`.
- **`/speckit.rsi-ab.gate`** — Runs `rsi-ab gate`, reports Shopify SimGym metrics (`ΔA2C`, `Bayesian P(B > A)`, `Between-Trial Sign Agreement & r`, `Goal Reached / Timeout / Loop`), extracts UX findings from discordant shopper traces, and emits a `ship | iterate | rollback | underpowered | error` verdict for `/speckit-converge`.

Optional lifecycle hooks: `after_implement` (scaffold an A/B simulation after building a UI change) and `before_converge` (run the behavioral gate before closing the feature).

## Spec-Driven Development (`github/spec-kit`)

This repository is initialized with [GitHub Spec Kit](https://github.com/github/spec-kit) for **Claude Code** (`.claude/skills/`), **Antigravity** (`.agents/skills/`), and **Gemini CLI** (`.gemini/commands/`), plus the bundled `bug` triage extension and our own `rsi-ab` extension.

- Project principles and non-negotiable guardrails live in [`.specify/memory/constitution.md`](.specify/memory/constitution.md).
- Feature workflow: `/speckit-specify` → `/speckit-plan` → `/speckit-tasks` → `/speckit-implement` → `/speckit-converge`.
- Bug-fixing workflow: `/speckit-bug-assess` → `/speckit-bug-fix` → `/speckit-bug-test`.
