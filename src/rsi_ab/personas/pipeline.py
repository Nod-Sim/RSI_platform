"""SimGym Stages 2–6: Product Preferences, Buyer Intents, Buyer Aggregation, 5D Archetypes, Prompt Composition.

Supports both paper versions:
- v1_feb: calibrated buy/browse split clip(round(a2c_mean * n), 1, n - 1)
- v2_may: sampled product target + fixed purchase-decision guide (defer purchase by default)
Also supports deterministic $0 keyword fallback when `llm=None`.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

import numpy as np
import pandas as pd

from ..config import ExperimentConfig
from ..llm import LLMProvider
from ..segmentation import allocate_agents, segment_sessions

KEYWORDS: dict[str, list[str]] = {
    "premium": ["luxury", "artisan", "handcraft", "handcrafted", "designer", "prestige", "premium"],
    "performance": ["durable", "commercial grade", "tested", "reliable", "professional-grade", "certified", "heavy duty"],
    "ethics": ["organic", "sustainable", "recycled", "fair trade", "eco", "ethical"],
}

MAY_PURCHASE_GUIDE = (
    "You are not committed to buying now. You only move toward purchase if the product feels clearly "
    "convincing for your persona and the store experience gives you enough confidence. It is acceptable "
    "to leave without adding anything to cart."
)
FEB_PURCHASE_PHRASES = [
    "You are ready to purchase.",
    "You are planning to buy.",
    "You are intending to make a purchase.",
]
FEB_BROWSE_PHRASES = [
    "You are researching options.",
    "You are comparing options before deciding.",
    "You are browsing to learn what is available.",
]

TIER_TEXT = {
    "budget": ("BUDGET", "price-conscious and value-focused"),
    "mid-range": ("MID-RANGE", "balances price against quality"),
    "premium": ("PREMIUM", "quality-first, price is secondary"),
}
DEPTH_TEXT = {
    "shallow": ("SHALLOW", "direct and focused, does not explore many options"),
    "moderate": ("MODERATE", "compares a handful of options before deciding"),
    "deep": ("DEEP", "researches thoroughly and explores many options"),
}
VALUE_BLOCKS = {
    "performance": (
        "Performance & Reliability",
        "You prioritize durability and proven effectiveness.",
        [
            "Durable and long-lasting construction",
            "Reliable and tested materials",
            "Clear product specifications and warranties",
            "Proven performance backed by customer feedback",
        ],
    ),
    "premium": (
        "Premium & Craftsmanship",
        "You prioritize luxury, craftsmanship, and prestige.",
        [
            "Fine materials and refined finishing",
            "Artisan or designer provenance",
            "Brand prestige and elevated presentation",
        ],
    ),
    "ethics": (
        "Ethics & Sustainability",
        "You prioritize sustainability and ethical sourcing.",
        [
            "Organic, recycled, or low-impact materials",
            "Fair-trade and transparent sourcing",
            "Credible environmental commitments",
        ],
    ),
}
TIER_PREFS = {
    "budget": [
        "Drawn to visible value signals like discounts, sales, and price comparisons",
        "Appreciate clear savings opportunities and transparent shipping thresholds",
        "Value social proof through ratings and reviews",
    ],
    "mid-range": [
        "Look for strong value rather than strictly the lowest price",
        "Compare a few options on price and quality before deciding",
        "Prefer storefronts with clear pricing, shipping, and return details",
    ],
    "premium": [
        "Expect polished presentation and high-quality product imagery",
        "Put off by cluttered promotions or aggressive discounting",
        "Value craftsmanship details, brand story, and trustworthy presentation",
    ],
}
VALUE_PREFS = {
    "performance": [
        "Look closely at customer ratings, detailed reviews, and product specifications",
        "Appreciate transparency about materials, care, and construction",
        "Prefer storefronts that support informed decision-making with clear product details",
    ],
    "premium": [
        "Look for material quality, provenance, and refined presentation",
        "Value curated collections and brand heritage",
    ],
    "ethics": [
        "Look for verifiable sustainability claims and transparent sourcing",
        "Prefer brands that clearly explain their production and environmental standards",
    ],
}

STAGE2_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["product_categories", "individual_products", "reasoning"],
    "properties": {
        "product_categories": {"type": "array", "items": {"type": "string"}},
        "individual_products": {"type": "array", "items": {"type": "string"}},
        "reasoning": {"type": "string"},
    },
}

STAGE5_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["buyer_id", "behavior", "values", "confidence", "reasoning"],
    "properties": {
        "buyer_id": {"type": "string"},
        "behavior": {
            "type": "object",
            "additionalProperties": False,
            "required": ["price_sensitivity", "exploration_depth"],
            "properties": {
                "price_sensitivity": {"type": "string", "enum": ["budget", "mid-range", "premium"]},
                "exploration_depth": {"type": "number"},
            },
        },
        "values": {
            "type": "object",
            "additionalProperties": False,
            "required": ["premium", "performance", "ethics"],
            "properties": {"premium": {"type": "number"}, "performance": {"type": "number"}, "ethics": {"type": "number"}},
        },
        "confidence": {
            "type": "object",
            "additionalProperties": False,
            "required": ["price_sensitivity", "exploration_depth", "premium", "performance", "ethics"],
            "properties": {
                k: {"type": "number"} for k in ("price_sensitivity", "exploration_depth", "premium", "performance", "ethics")
            },
        },
        "reasoning": {"type": "string"},
    },
}


def depth_label(score: float) -> str:
    return "shallow" if score < 0.35 else ("moderate" if score < 0.65 else "deep")


def price_label(gap: float | None) -> str | None:
    if gap is None:
        return None
    return "budget" if gap > 0.5 else ("mid-range" if gap >= 0.3 else "premium")


def extract_product_preferences(
    llm: LLMProvider | None,
    shop_name: str,
    industry: str,
    sessions: pd.DataFrame,
    events: pd.DataFrame,
    cluster: int,
    paper_version: str,
) -> dict[str, Any]:
    """Stage 2: Extract up to 10 broad categories & 10 popular products for one (shop, cluster)."""
    sids = set(sessions.loc[sessions["cluster"] == cluster, "session_id"])
    ev = events[events["session_id"].isin(sids)]
    if ev.empty:
        return {"product_categories": ["featured products"], "individual_products": [], "reasoning": "no events"}

    if llm is None:
        cats = ev["category"].dropna().astype(str).value_counts().head(10).index.tolist()
        prods = ev["title"].dropna().astype(str).value_counts().head(10).index.tolist()
        return {"product_categories": cats or ["products"], "individual_products": prods, "reasoning": "frequency fallback"}

    browsed = ev[ev["action"] == "view"].groupby(["category", "title"]).size().sort_values(ascending=False).head(200)
    bought = ev[ev["action"] == "purchase"].groupby(["category", "title"]).size().sort_values(ascending=False).head(100)
    fmt = lambda tbl: "\n".join(f"- {c} | {t} | {n}" for (c, t), n in tbl.items()) or "(none)"
    user = (
        f"Shop: {shop_name}\nIndustry: {industry}\nCluster: {cluster}\n\n"
        f"Browsed products (category | title | sessions):\n{fmt(browsed)}\n\n"
        f"Purchased products:\n{fmt(bought)}\n\n"
        'Return: product_categories (up to 10 broad generic themes like "sneakers" or "hoodies", never bundles, sizes, '
        "discounts, or UI details); individual_products (up to 10 popular items in this cluster); reasoning (brief)."
    )
    sys_msg = "You are an e-commerce analyst." if paper_version == "v1_feb" else "You extract shopper product preferences from e-commerce data."
    out, _ = llm.complete_json(sys_msg, user, STAGE2_SCHEMA, name="stage2")
    out["product_categories"] = out.get("product_categories", ["products"])[:10]
    out["individual_products"] = out.get("individual_products", [])[:10]
    return out


def generate_intents(
    paper_version: str,
    prefs: dict[str, Any],
    n: int,
    a2c_mean: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Stage 3: Generate shopping intents (v1 calibrated buy/browse split vs v2 fixed purchase-decision guide)."""
    cats = prefs.get("product_categories") or ["products"]
    order = cats * (n // len(cats) + 1)
    rng.shuffle(order)

    if paper_version == "v1_feb":
        k_buy = int(np.clip(round(a2c_mean * n), 1, n - 1)) if n >= 2 else round(a2c_mean * n)
        buy_idx = set(rng.sample(range(n), k_buy))
        return [
            {
                "category": order[i],
                "purchase_focused": i in buy_idx,
                "text": f"You are looking for {order[i]}. {rng.choice(FEB_PURCHASE_PHRASES if i in buy_idx else FEB_BROWSE_PHRASES)}",
            }
            for i in range(n)
        ]

    # v2_may: product target + fixed purchase-decision guide
    return [
        {
            "category": order[i],
            "purchase_focused": None,
            "text": f"You are looking for {order[i]}. You are researching options.\n{MAY_PURCHASE_GUIDE}",
        }
        for i in range(n)
    ]


def aggregate_buyers(chosen: pd.DataFrame, events: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Stage 4: Aggregate centroid-proximate sessions to buyer-level behavioral summaries."""
    out: dict[str, dict[str, Any]] = {}
    for buyer_id in dict.fromkeys(chosen["buyer_token"].astype(str)):
        hs = chosen[chosen["buyer_token"].astype(str) == buyer_id]
        ev = events[events["session_id"].isin(hs["session_id"])]
        cols = [c for c in ("action", "category", "title", "price", "description") if c in ev.columns]
        out[buyer_id] = {
            "buyer_token": buyer_id,
            "sessions": len(hs),
            "a2c_rate": float((hs["a2c"] > 0).mean()),
            "checkout_rate": float((hs["checkout"] > 0).mean()) if "checkout" in hs else 0.0,
            "purchase_rate": float((hs["purchase"] > 0).mean()) if "purchase" in hs else 0.0,
            "avg_cart_value": float(hs.loc[hs["a2c"] > 0, "cart_value"].mean()) if ("cart_value" in hs and (hs["a2c"] > 0).any()) else None,
            "avg_order_value": float(hs.loc[hs["purchase"] > 0, "order_value"].mean()) if ("order_value" in hs and (hs["purchase"] > 0).any()) else None,
            "mean_duration_s": float(hs["duration_s"].mean()) if "duration_s" in hs else 0.0,
            "mean_searches": float(hs["searches"].mean()) if "searches" in hs else 0.0,
            "mean_product_views": float(hs["product_views"].mean()) if "product_views" in hs else 0.0,
            "mean_distinct_items": float(hs["distinct_items"].mean()) if "distinct_items" in hs else float(hs["product_views"].mean()),
            "interactions": ev[cols].to_dict("records"),
        }
    return out


def _category_price_gap(buyer: dict[str, Any]) -> float | None:
    inter = pd.DataFrame(buyer["interactions"])
    if inter.empty or "price" not in inter or "category" not in inter:
        return None
    gaps, weights = [], []
    for _, grp in inter.groupby("category"):
        bought = grp.loc[grp["action"] == "purchase", "price"].dropna()
        seen = grp.loc[grp["action"] == "view", "price"].dropna()
        if len(bought) and len(seen) and float(seen.max()) > 0:
            gaps.append(max(0.0, (float(seen.max()) - float(bought.mean())) / float(seen.max())))
            weights.append(len(bought))
    return float(np.average(gaps, weights=weights)) if gaps else None


def _exploration_score(buyer: dict[str, Any], shop_sessions: pd.DataFrame) -> float:
    pairs = [
        ("duration_s", "mean_duration_s"),
        ("searches", "mean_searches"),
        ("product_views", "mean_product_views"),
        ("distinct_items", "mean_distinct_items"),
    ]
    ranks = [float((shop_sessions[col] <= buyer[key]).mean()) for col, key in pairs if col in shop_sessions]
    return float(np.mean(ranks)) if ranks else 0.5


def _value_keyword_signals(buyer: dict[str, Any]) -> dict[str, dict[str, float | None]]:
    inter = pd.DataFrame(buyer["interactions"])
    out: dict[str, dict[str, float | None]] = {}
    for axis, words in KEYWORDS.items():
        if inter.empty:
            out[axis] = {"browsed_share": None, "purchased_share": None}
            continue
        desc = inter["description"].fillna("") if "description" in inter else ""
        txt = (inter["title"].fillna("").astype(str) + " " + desc).str.lower()
        pat = re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")", re.IGNORECASE)
        hits = txt.str.contains(pat, regex=True)
        br = inter["action"] == "view"
        pu = inter["action"] == "purchase"
        out[axis] = {
            "browsed_share": round(float(hits[br].mean()), 3) if br.any() else None,
            "purchased_share": round(float(hits[pu].mean()), 3) if pu.any() else None,
        }
    return out


def build_archetype(
    llm: LLMProvider | None,
    buyer: dict[str, Any],
    shop_sessions: pd.DataFrame,
    shop_events: pd.DataFrame,
) -> dict[str, Any]:
    """Stage 5: Construct 5-dimensional buyer archetype (2 behavioral + 3 value dimensions)."""
    gap = _category_price_gap(buyer)
    expl = _exploration_score(buyer, shop_sessions)
    val_sig = _value_keyword_signals(buyer)
    rule_tier = price_label(gap)

    if rule_tier is None:
        # Fallback tier from buyer's mean viewed price percentile in the catalog
        inter = pd.DataFrame(buyer["interactions"])
        if not inter.empty and "price" in inter and not shop_events.empty and "price" in shop_events:
            pct = float((shop_events["price"].dropna() <= inter["price"].dropna().mean()).mean())
            fallback_tier = "budget" if pct < 1 / 3 else ("mid-range" if pct < 2 / 3 else "premium")
        else:
            fallback_tier = "mid-range"
    else:
        fallback_tier = rule_tier

    signals = {
        "buyer_id": buyer["buyer_token"],
        "price": {"gap_max_browsed_vs_avg_purchased": None if gap is None else round(gap, 3), "rule_label": rule_tier},
        "exploration": {"score": round(expl, 3), "regime": depth_label(expl)},
        "values_keyword_shares": val_sig,
        "funnel": {k: buyer[k] for k in ("sessions", "a2c_rate", "checkout_rate", "purchase_rate", "avg_order_value")},
    }

    if llm is None:
        # Deterministic $0 scoring directly from keyword shares (revealed purchase preference weighted 2x)
        vals: dict[str, float] = {}
        for axis in ("premium", "performance", "ethics"):
            b_sh = val_sig[axis]["browsed_share"] or 0.0
            p_sh = val_sig[axis]["purchased_share"]
            score = min(1.0, (b_sh + (2.0 * p_sh if p_sh is not None else b_sh)) / 1.5)
            vals[axis] = round(score, 3)
        return {
            "buyer_id": buyer["buyer_token"],
            "behavior": {"price_sensitivity": fallback_tier, "exploration_depth": round(expl, 3)},
            "values": vals,
            "confidence": {k: 0.5 for k in ("price_sensitivity", "exploration_depth", "premium", "performance", "ethics")},
            "reasoning": "deterministic signal fallback",
            "signals": signals,
        }

    system = (
        "You construct buyer archetypes for e-commerce simulations. Apply deterministic rules: "
        "price_sensitivity is budget if gap > 50%, mid-range if 30-50%, premium if < 30%. "
        "Score premium, performance, and ethics in [0, 1] from browsed vs purchased keyword shares."
    )
    out, _ = llm.complete_json(system, json.dumps(signals, default=str), STAGE5_SCHEMA, name="stage5")
    out["buyer_id"] = buyer["buyer_token"]
    out["behavior"]["exploration_depth"] = round(expl, 3)
    if rule_tier is not None:
        out["behavior"]["price_sensitivity"] = rule_tier
    out["signals"] = signals
    return out


def compose_prompt(
    intent: dict[str, Any],
    archetype: dict[str, Any],
    products: dict[str, Any],
) -> str:
    """Stage 6: Compose final structured shopper prompt (SimGym Figure 6/7 layout)."""
    ps = archetype["behavior"]["price_sensitivity"]
    dl = depth_label(float(archetype["behavior"]["exploration_depth"]))
    vals = archetype["values"]
    shown = [k for k in ("premium", "performance", "ethics") if vals.get(k, 0.0) >= 0.5] or [
        max(("premium", "performance", "ethics"), key=lambda k: vals.get(k, 0.0))
    ]
    lines = [
        "INTENT",
        intent["text"],
        "",
        "SHOPPING PROFILE",
        f"Price Tier: {TIER_TEXT[ps][0]} - {TIER_TEXT[ps][1]}",
        f"Exploration Depth: {DEPTH_TEXT[dl][0]} - {DEPTH_TEXT[dl][1]}",
        "",
        "WHAT YOU VALUE",
    ]
    for v in shown:
        title, desc, bullets = VALUE_BLOCKS[v]
        lines += [title, desc, "You look for:"] + [f"  - {b}" for b in bullets]
    lines += ["", "SHOPPING EXPERIENCE PREFERENCES", f"{TIER_TEXT[ps][0].title()} Tier Preferences"] + [
        f"  - {p}" for p in TIER_PREFS[ps]
    ]
    for v in shown:
        lines += [f"{v.title()} Value Preferences"] + [f"  - {p}" for p in VALUE_PREFS[v]]
    cats = products.get("product_categories") or []
    lines += ["", "PRODUCT PREFERENCES", "Categories: " + ", ".join(cats[:10])]
    if products.get("individual_products"):
        lines.append("Popular products: " + ", ".join(products["individual_products"][:10]))
    return "\n".join(lines)


def build_traffic_grounded_population(
    cfg: ExperimentConfig,
    llm: LLMProvider | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run full SimGym Stages 1–6 on historical session + event CSVs."""
    pop = cfg.population
    assert pop.sessions_path and pop.events_path
    sessions = pd.read_csv(pop.sessions_path)
    events = pd.read_csv(pop.events_path)

    if "shop_id" in sessions.columns and cfg.target.shop_id in set(sessions["shop_id"].astype(str)):
        sessions = sessions[sessions["shop_id"].astype(str) == cfg.target.shop_id].copy()
        if "shop_id" in events.columns:
            events = events[events["shop_id"].astype(str) == cfg.target.shop_id].copy()

    if "buyer_token" not in sessions.columns:
        sessions["buyer_token"] = sessions.get("buyer_id", "anon-" + sessions["session_id"].astype(str))
    sessions["buyer_token"] = sessions["buyer_token"].where(
        sessions["buyer_token"].notna(), "anon-" + sessions["session_id"].astype(str)
    )

    seg = segment_sessions(sessions, pop.segmentation, seed=cfg.seed)
    cs, st = seg.sessions, seg.cluster_table
    excluded = set(pop.segmentation.exclude_cohorts)
    keep = st[~st["cohort"].isin(excluded)]
    if keep.empty:
        keep = st

    counts = dict(zip(keep.index.tolist(), allocate_agents(pop.n_agents, keep["share"].tolist())))
    rng = random.Random(cfg.seed)
    agents: list[dict[str, Any]] = []
    clusters: list[dict[str, Any]] = []

    for cid, n in counts.items():
        if n <= 0:
            continue
        prefs = extract_product_preferences(
            llm,
            cfg.target.shop_name,
            cfg.target.industry,
            cs,
            events,
            int(cid),
            pop.paper_version,
        )
        a2c_mean = float(st.loc[cid, "a2c_rate"])
        its = generate_intents(pop.paper_version, prefs, n, a2c_mean, rng)
        pool = cs[cs["cluster"] == cid]
        chosen = pool.nsmallest(min(n, len(pool)), "dist")
        buyers = aggregate_buyers(chosen, events)
        archetypes = {bid: build_archetype(llm, b, cs, events) for bid, b in buyers.items()}

        tokens = chosen["buyer_token"].astype(str).tolist()
        tokens = (tokens * (n // max(len(tokens), 1) + 1))[:n]
        if pop.paper_version == "v2_may":
            tokens = [rng.choice(tokens) for _ in range(n)]

        cohort_name = str(st.loc[cid, "cohort"])
        for i in range(n):
            arch = archetypes[tokens[i]]
            agents.append(
                {
                    "agent_id": f"{cfg.target.shop_id}-{len(agents):04d}",
                    "shop_id": cfg.target.shop_id,
                    "cluster": int(cid),
                    "cohort": cohort_name,
                    "buyer_token": tokens[i],
                    "intent": its[i],
                    "archetype": arch,
                    "products": prefs,
                    "prompt": compose_prompt(its[i], arch, prefs),
                }
            )
        clusters.append(
            {
                "cluster": int(cid),
                "cohort": cohort_name,
                "share": round(float(st.loc[cid, "share"]), 4),
                "a2c_rate": round(a2c_mean, 4),
                "agents": int(n),
                "products": prefs,
            }
        )

    return agents, clusters, seg.metadata
