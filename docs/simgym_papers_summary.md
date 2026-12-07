# Shopify SimGym Papers Summary (v1 Feb 2026 & v2 May 2026)

Permanent technical reference for the two Shopify SimGym papers:

- **v1 (FEB):** *SimGym: Traffic-Grounded Browser Agents for Offline A/B Testing in E-Commerce* — Castelo et al., Shopify (arXiv:2602.01443v1, 1 Feb 2026) — [simgym_2602.01443.pdf](simgym_2602.01443.pdf)
- **v2 (MAY):** *SimGym: A Framework for A/B Test Simulation in E-Commerce with Traffic-Grounded VLM Agents* — Li, Malik, Foumani, Castelo et al., Shopify (arXiv:2605.19219v1, 19 May 2026) — [simgym_2605.19219/simgym_2605.19219.pdf](simgym_2605.19219/simgym_2605.19219.pdf)

---

## 1. High-Level Architecture

Both papers organize SimGym into three modular pillars:

```mermaid
flowchart LR
    A["Production Clickstream<br/>(Sessions + Product Events)"] --> B["Pillar 1: Persona Generation<br/>(6-Stage Pipeline)"]
    B --> C["Synthetic Buyer Population<br/>(600 agents / shop)"]
    C --> D["Pillar 2: Live-Browser Agent<br/>Control vs Treatment Storefronts"]
    D --> E["Session Logs &<br/>Actual Add-to-Cart Events"]
    E --> F["Pillar 3: Evaluation Protocol<br/>(ΔA2C Alignment & Correlation)"]
    G["Human Ground Truth<br/>(Filtered Theme Switches / Real A/B)"] --> F
```

---

## 2. Pillar 1 — Traffic-Grounded Persona Generation (6-Stage Pipeline)

Both papers use the same 6-stage pipeline with **one major change in Stage 3** between v1 and v2. In v2, Shopify explicitly ensures the clickstream used for persona generation is **temporally disjoint** from the A/B test period to prevent evaluation leakage.

```mermaid
flowchart TD
    S0["Raw Clickstream<br/>(Session Metrics + Product Interactions)"] --> S1["Stage 1: Session-Level Clustering<br/>z-score standardize → k-means++ (k=5)"]
    S1 --> S2["Track 1 — Stage 2: Product Preference Extraction<br/>LLM reads cluster's browsed/purchased items<br/>→ up to 10 broad categories + 10 popular products"]
    S2 --> S3["Track 1 — Stage 3: Buyer Intent Generation<br/>v1: calibrated buy/browse split (ā·n)<br/>v2: product target + fixed purchase-decision guide"]
    S1 --> S4["Track 2 — Stage 4: Buyer Behavior Aggregation<br/>Select n sessions nearest centroid → aggregate to buyer grain"]
    S4 --> S5["Track 2 — Stage 5: Buyer Archetype Construction<br/>2 behavioral dims (from stats) + 3 value dims (keyword shares + LLM)"]
    S3 --> S6["Stage 6: Prompt Composition<br/>1:1 pairing of Intent + Archetype (same cluster) + Product Preferences"]
    S5 --> S6
```

### Stage-by-Stage Breakdown

#### Stage 1: Session-Level Clustering
- **Input:** Storefront session records spanning 5 feature groups:
  1. Engagement (`duration`, `event count`)
  2. Exploration depth (`product views`, `distinct items`)
  3. Search behavior (`search count`)
  4. Funnel progression (`add-to-cart`, `checkout`, `purchase`)
  5. Economic value (`cart value`, `order value`)
- **Method:** Z-score standardize all features across sessions → `k-means` with `k-means++` initialization, early stopping on centroid displacement.
- **Cluster count:** `k = 5`, selected via elbow-style inertia analysis, cluster-size balance, and qualitative interpretability. Retain each session's standardized distance to its centroid as an uncertainty/proximity score.
- **Empirical cohorts observed (v2 Table 5, 50-shop golden set):**

| Cluster | % of All Sessions | A2C Rate | Bounce Rate | Role in v2 Evaluation |
|---|---:|---:|---:|---|
| Immediate bouncers | 59.1% | 0.0% | 100% | Excluded (zero UI engagement signal) |
| **Skimmers** | **26.4%** (64.5% of engaged) | **9.5%** | 0% | **Primary v2 evaluation cohort** (`r = 0.89` with whole-shop engaged ΔA2C) |
| Engaged browsers | 11.2% | 32.3% | 0% | Too small per shop for stable ΔA2C |
| Purchase-ready | 2.4% | 90.1% | 0% | Too small per shop for stable ΔA2C |
| Deep researchers | 0.9% | 27.8% | 0% | Too small per shop for stable ΔA2C |

#### Stage 2: Product Preference Extraction (Track 1)
- **Input:** Per `(shop, cluster)` pair — shop metadata (name, industry), cluster ID, aggregated summary of browsed and purchased products.
- **Method:** LLM (v2 specifies **GPT-5**) prompted as an e-commerce analyst outputs structured JSON:
  - `product_categories`: up to 10 broad, generic themes (e.g., `"sneakers"`, `"athletic wear"` — no shop-specific SKUs).
  - `individual_products`: up to 10 items unusually popular in the cluster.
  - `reasoning`: brief justification.

#### Stage 3: Buyer Intent Generation (Track 1) — *Key v1 → v2 Difference*
- **v1 (Feb 2026):** Calibrated binary split per cluster. Given cluster mean A2C $\bar{a}$ and $n$ agents:
  $$\text{purchase\_count} = \operatorname{clip}(\operatorname{round}(\bar{a} \cdot n),\, 1,\, n - 1)$$
  Remainder gets browsing-focused intents. Strict two-sentence template: `"You are looking for [category]. [Cart intention]."` (e.g., `"You are ready to purchase."` vs `"You are researching options."`).
- **v2 (May 2026):** **Replaces the binary buy/browse split** with two components:
  1. `product_target`: sampled from Stage 2 categories for that cluster.
  2. `purchase_decision_guide`: a **fixed instruction** telling the agent to research available options, **defer purchase by default**, and add to cart only when the product clearly fits the assigned archetype and the storefront provides sufficient purchase confidence.
- **Shared constraint:** Forbid mentions of bundles, sizes, discounts, or UI-specific details so intents remain reusable across control and treatment variants.

#### Stage 4: Buyer Behavior Aggregation (Track 2)
- **Key conceptual shift:** Stage 1 clusters at the **session level**; Stages 4–5 build personas at the **buyer level**.
- **Method:** For each `(shop, cluster)` allocated $n$ agents, take the **$n$ sessions closest to the cluster centroid** (most representative examples), map them to their buyers, and aggregate each buyer's cross-session history: session count, funnel rates (A2C, checkout, purchase), average cart/order values, and product interaction history.

#### Stage 5: Buyer Archetype Construction (Track 2)
Multi-dimensional continuous profile (traits coexist rather than mutually exclusive labels):

| Dimension | Category | How It Is Computed | Thresholds / Regimes |
|---|---|---|---|
| **Price sensitivity** | Behavioral (*how*) | Gap between max browsed price and avg purchased price, with category-aware normalization | Budget (`>50%` gap), Mid-range (`30–50%`), Premium (`<30%`) |
| **Exploration depth** | Behavioral (*how*) | 0–1 score from session duration, search count, and product views | Shallow (`0–0.35`), Moderate (`0.35–0.65`), Deep (`0.65–1.0`) |
| **Premium focus** | Values (*why*) | Keyword prevalence (e.g., `"handcrafted"`) in browsed vs. purchased items | Continuous score + confidence + rationale |
| **Performance focus** | Values (*why*) | Keyword prevalence (e.g., `"commercial grade"`, `"durable"`) in browsed vs. purchased items | Continuous score + confidence + rationale |
| **Ethics focus** | Values (*why*) | Keyword prevalence (e.g., `"organic"`, sustainability terms) in browsed vs. purchased items | Continuous score + confidence + rationale |

- Comparing browsed vs. purchased keyword share separates general browsing interest from **revealed purchase preference** (e.g., 30% ethical in browsing vs. 100% in purchasing).
- An LLM (v2: **GPT-5**) combines these signals with a category-aware taxonomy and deterministic rules into structured JSON (scores, confidence estimates, reasoning traces).

#### Stage 6: Prompt Composition
- 1:1 pairing of a Stage 3 **Intent** with a Stage 5 **Buyer Archetype** from the same cluster, plus Stage 2 **Product Preferences**.
- Operationalized into **Shopping Experience Preferences** at the intersection of behavioral + value dimensions (e.g., *Budget* → responsive to discounts, social proof, urgency; *Performance* → attention to specs, reviews, material transparency).

---

## 3. Pillar 2 — Live-Browser Agent Architecture

```mermaid
flowchart TD
    O["1. Observe<br/>URL + DOM Accessibility Tree (with element IDs)<br/>+ Page Screenshot (v2 VLM)"] --> P["2. Plan<br/>Prompt = Goal + Persona + Full Episodic Memory<br/>+ Current State + Guardrails<br/>→ Schema-constrained JSON (reasoning, stop?, next_action)"]
    P -->|"stop = true"| End["Terminate & Log Outcome<br/>(A2C measured from live cart state/events)"]
    P -->|"continue"| A["3. Act<br/>Browser Controller executes action<br/>(click, type, scroll, navigate) on live site"]
    A --> U["4. Update Memory<br/>Append reasoning, action, page transition, errors"]
    U --> G{"Guardrails Check<br/>Loop detected? Step/time limit?<br/>Unrecoverable error?"}
    G -->|"pass"| O
    G -->|"triggered"| End
```

### Core Mechanisms
1. **Web Perception:**
   - **v1:** DOM-derived **accessibility tree** only (headings, buttons, links, inputs with unique numeric element IDs). Compact and theme-agnostic, but blind to purely visual/layout changes.
   - **v2:** **Multimodal VLM** — accessibility tree **plus rendered page screenshot** at every step. Captures hero redesigns, imagery, typography, color, banner prominence, and layout density while keeping stable DOM-grounded element targeting.
2. **Action Planning:** Single schema-constrained model call per step returning reasoning, termination decision, and structured action (`type`, `target_element_id`, `arguments`). v2 uses **Stagehand** (Browserbase) as the browser controller.
3. **Episodic Session Memory:** Full accumulated session log (initial context, step-by-step reasoning, actions, outcomes, browser errors) passed at **every step**—no sliding-window truncation or RAG. Removing memory causes navigation collapse (loops jump to 45.7% in v1, 70.7% in v2; alignment drops to random/below-random).
4. **Guardrails:**
   - Infinite-loop protection (detects repeated identical actions)
   - Step and wall-clock time limits
   - Model retry logic (retrying failed API calls with error context)
   - Error propagation (feeding browser execution errors back to the agent so it can recover)
5. **Paired Arm Execution:** The **same 600 agents** browse both the control and treatment storefronts in fresh browser contexts, repeated for **2 trials** (averaged) to reduce stochastic variance.

---

## 4. Pillar 3 — Ground Truth & Evaluation Protocol

### Ground Truth Construction
- **v1 (20 shops, 12 countries):** Observational **before-and-after theme switches** aggressively filtered to remove confounders (promotions, seasonality, merchandising/assortment shifts, pricing changes, new-store ramp-up), cross-checked with **Double Machine Learning (DML)**, and requiring DOM-observable non-trivial changes.
- **v2 (50 shops, 16 countries, 11 industries):** Real **randomized A/B tests** of visually driven theme changes, stratified by change magnitude using **Gemini 3 Pro** (VLM over screenshots + parsed DOM), with the same confounder/quality filters.

### Metrics
- **Primary outcome:** Add-to-Cart (A2C) rate shift: $\Delta\text{A2C} = \text{A2C}_{\text{treat}} - \text{A2C}_{\text{ctrl}}$.
- **Sign Alignment Rate:** % of shops where $\operatorname{sign}(\Delta\text{A2C}_{\text{agent}}) = \operatorname{sign}(\Delta\text{A2C}_{\text{human}})$.
  - v2 95% CI: percentile bootstrap over the $n=50$ shops ($B = 10{,}000$ resamples).
- **Pearson Correlation ($r$):** Linear agreement of $\Delta\text{A2C}$ magnitudes across shops.
  - v2 95% CI: Fisher $z$-transform ($SE = 1/\sqrt{n-3}$).
- **Bayesian Alignment Probability (v1 only):** Posterior probability that the agent shift has the human direction (captures finite-sample confidence per shop; prior not specified in paper).
- **Best-run slope (v1):** `0.57` (simulated effect magnitudes are compressed relative to human shifts).
- **Qualitative / Behavioral Auditing:** LLM evaluator audits session logs for spurious failures (loops, out-of-stock attempts, intent mismatches) and categorizes diverged agents (`Product Not Found`, `No A2C Decision`, `Failed to Add`, `Stuck in Loop`, `Price Rejection`, `Theme Exit`).

---

## 5. Side-by-Side Comparison: v1 (Feb) vs v2 (May)

| Dimension | v1 — `arXiv:2602.01443` (Feb 2026) | v2 — `arXiv:2605.19219` (May 2026) |
|---|---|---|
| **Perception** | Text-only (Accessibility tree) | **Multimodal VLM** (Accessibility tree + Screenshot) |
| **Stage 3 Intent** | Calibrated buy/browse split (`clip(round(ā·n), 1, n-1)`) | Product target + **fixed purchase-decision guide** (defer by default) |
| **Models named** | Not named | Persona: **GPT-5**; Agent: **Gemini 3 Flash** / **GPT-OSS**; Change eval: **Gemini 3 Pro** |
| **Browser controller** | Generic live browser | **Stagehand** (Browserbase) |
| **Ground truth** | 20 shops, filtered before/after theme switches (+ DML check) | **50 shops**, real **A/B tests** of visually driven theme changes |
| **Eval cohort** | All simulated cohorts | **Skimmers cohort** (64.5% of engaged traffic; `r = 0.89` with whole-shop engaged ΔA2C) |
| **Sample size** | 600 agents/shop × 2 runs | 600 agents/shop × 2 trials (~5.3 min/shop on Gemini 3 Flash) |
| **Headline result** | **69% alignment**, **0.64 r**, **0.69 align prob** | **77% alignment** [66, 87], **0.55 r** [0.32, 0.72] |
| **Text-only result** | 69% alignment, 0.64 r (DOM-filtered 20 shops) | 70% alignment [58, 82], 0.49 r (Gemini 3 Flash text-only) |
| **Open-source model** | Not reported | GPT-OSS text-only: 59% alignment, 0.41 r (12.8 min/shop) |
| **No-Memory ablation** | 55% alignment, 0.29 r (45.7% loops, 54.9% timeouts) | **42% alignment**, **0.00 r** (70.7% of diverged stuck in loops) |
| **No-Persona ablation** | Intent Only: 52% align, 0.27 r · Generic Persona: 62% align, 0.27 r (slope 0.18 vs 0.57) | Shopping Intent Only: 44% align, 0.02 r · Product Only: 51% align, -0.14 r |

---

## 6. Key Findings & Unspecified Details (What Any Open-Source Harness Must Handle)

### Proven Necessary Ingredients
1. **Episodic full-session memory is non-negotiable** — without it, navigation collapses into loops and predictive validity drops to chance.
2. **Store-grounded multi-dimensional personas are essential** — generic/donor personas preserve navigation (90% completion) and even direction, but flatten effect magnitude (slope 0.18 vs 0.57) due to buyer-distribution shift.
3. **Multimodal vision adds +7 pp alignment** on visual/layout changes (70% → 77%), and is critical whenever A/B variants touch visual hierarchy, badges, grids, or imagery.
4. **Sample size matters:** 50–60 agents has high variance (v1: ~51% between-run sign agreement; v2: 67% alignment with wide CI). Signal stabilizes between **300–600 agents** across 2 trials.

### Details Left Unspecified by Both Papers (Require Configurable Design Choices)
- Exact formula for `exploration_depth` (0–1 normalization of duration, searches, views).
- Exact category-aware normalization formula for `price_sensitivity`.
- Exact keyword lexicons for `premium`, `performance`, and `ethics` focus.
- Exact step limits, wall-clock timeouts, loop-detection rules, and system/action prompt wording.
- Exact Bayesian prior for v1's alignment probability.
- How to adapt when a user does **not** have production clickstreams (e.g., cold-start persona priors, GA4/PostHog/CSV ingestion, or alternative clustering/statistical segmentation methods).
