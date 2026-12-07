"""Stage 1: Pluggable statistical segmentation for historical e-commerce sessions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture

from ..config import SegmentationConfig


@dataclass
class SegmentationResult:
    sessions: pd.DataFrame          # includes 'cluster' and 'dist' columns
    cluster_table: pd.DataFrame     # indexed by cluster: share, a2c_rate, bounce, views, cohort
    metadata: dict[str, Any]


def scale_matrix(X: np.ndarray, mode: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Standardize feature matrix according to config ('zscore', 'robust', 'log1p_zscore', 'none')."""
    X = np.asarray(X, dtype=float)
    if mode == "none":
        return X.copy(), {"mode": "none"}
    if mode == "log1p_zscore":
        X_pos = np.log1p(np.maximum(X, 0.0))
        mu, sd = X_pos.mean(axis=0), X_pos.std(axis=0)
        sd[sd == 0] = 1.0
        return (X_pos - mu) / sd, {"mode": mode, "mu": mu.tolist(), "sd": sd.tolist()}
    if mode == "robust":
        med = np.median(X, axis=0)
        q75, q25 = np.percentile(X, [75, 25], axis=0)
        iqr = q75 - q25
        iqr[iqr == 0] = 1.0
        return (X - med) / iqr, {"mode": mode, "median": med.tolist(), "iqr": iqr.tolist()}
    # Default: SimGym z-score standardization
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd, {"mode": "zscore", "mu": mu.tolist(), "sd": sd.tolist()}


def name_cohorts(sessions: pd.DataFrame) -> pd.DataFrame:
    """Assign human-readable behavioral cohort labels matching SimGym v2 Table 5."""
    g = sessions.groupby("cluster")
    bounce_col = (
        g["n_events"].apply(lambda x: float((x <= 1).mean()))
        if "n_events" in sessions
        else g["product_views"].apply(lambda x: float((x <= 1).mean()))
    )
    st = pd.DataFrame(
        {
            "n_sessions": g.size(),
            "share": g.size() / len(sessions),
            "a2c_rate": g["a2c"].apply(lambda x: float((x > 0).mean())),
            "bounce": bounce_col,
            "views": g["product_views"].mean(),
        }
    )
    names: dict[Any, str] = {}
    remaining = list(st.index)

    for label, col in (
        ("immediate_bouncers", "bounce"),
        ("purchase_ready", "a2c_rate"),
        ("deep_researchers", "views"),
    ):
        if not remaining:
            break
        best = st.loc[remaining, col].idxmax()
        names[best] = label
        remaining.remove(best)

    remaining.sort(key=lambda c: -float(st.loc[c, "share"]))
    fallback_names = ["skimmers", "engaged_browsers"]
    for idx, cid in enumerate(remaining):
        names[cid] = fallback_names[idx] if idx < len(fallback_names) else f"segment_{cid}"

    st["cohort"] = st.index.map(names)
    return st


def allocate_agents(n_agents: int, shares: list[float]) -> list[int]:
    """Largest-remainder proportional allocation of n_agents across active clusters."""
    arr = np.asarray(shares, dtype=float)
    total = float(arr.sum())
    if total <= 0:
        arr = np.ones_like(arr)
        total = float(arr.sum())
    raw = arr * n_agents / total
    counts = np.floor(raw).astype(int)
    rem = int(n_agents - counts.sum())
    if rem > 0:
        counts[np.argsort(-(raw - counts))[:rem]] += 1
    return counts.tolist()


def _empirical_centroid_distances(Z: np.ndarray, labels: np.ndarray) -> np.ndarray:
    dists = np.zeros(len(labels), dtype=float)
    for cid in np.unique(labels):
        mask = labels == cid
        center = Z[mask].mean(axis=0)
        dists[mask] = np.linalg.norm(Z[mask] - center, axis=1)
    return dists


def segment_sessions(
    sessions: pd.DataFrame,
    cfg: SegmentationConfig,
    seed: int = 0,
) -> SegmentationResult:
    """Apply the configured statistical segmentation method to session features."""
    missing = [c for c in cfg.features if c not in sessions.columns]
    if missing:
        raise ValueError(f"Sessions data is missing configured feature columns: {missing}")

    s = sessions.copy()
    k = min(cfg.k, max(2, len(s)))
    X = s[cfg.features].fillna(0.0).to_numpy(dtype=float)
    Z, scale_meta = scale_matrix(X, cfg.scaling)

    meta: dict[str, Any] = {"method": cfg.method, "k": k, "scaling": scale_meta, "features": list(cfg.features)}

    if cfg.method == "kmeans":
        km = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=cfg.n_init,
            max_iter=cfg.max_iter,
            tol=1e-4,
            random_state=seed,
        ).fit(Z)
        labels = km.labels_
        dists = np.linalg.norm(Z - km.cluster_centers_[labels], axis=1)
        meta["inertia"] = float(km.inertia_)
    elif cfg.method == "gmm":
        cov_type = str(cfg.params.get("covariance_type", "full"))
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=cov_type,
            n_init=min(cfg.n_init, 5),
            max_iter=cfg.max_iter,
            random_state=seed,
        ).fit(Z)
        labels = gmm.predict(Z)
        probs = gmm.predict_proba(Z)
        # Uncertainty/distance = 1 - posterior confidence in assigned component
        dists = 1.0 - probs[np.arange(len(labels)), labels]
        meta["bic"] = float(gmm.bic(Z))
        meta["aic"] = float(gmm.aic(Z))
    elif cfg.method == "agglomerative":
        linkage = str(cfg.params.get("linkage", "ward"))
        agg = AgglomerativeClustering(n_clusters=k, linkage=linkage)
        labels = agg.fit_predict(Z)
        dists = _empirical_centroid_distances(Z, labels)
        meta["linkage"] = linkage
    elif cfg.method == "rules":
        # Interpretable funnel + depth rule segmentation (5 canonical e-commerce segments)
        views = s["product_views"].fillna(0)
        a2c = s["a2c"].fillna(0)
        n_ev = s["n_events"].fillna(views) if "n_events" in s else views
        q_high_views = float(views[views > 1].quantile(0.85)) if (views > 1).any() else 5.0
        labels = np.full(len(s), 1, dtype=int)  # 1 = skimmers
        labels[n_ev <= 1] = 0                   # 0 = immediate_bouncers
        labels[(n_ev > 1) & (views >= max(3.0, q_high_views / 2))] = 2  # 2 = engaged_browsers
        labels[views >= max(6.0, q_high_views)] = 4                     # 4 = deep_researchers
        labels[a2c > 0] = 3                                             # 3 = purchase_ready
        dists = _empirical_centroid_distances(Z, labels)
    else:
        raise ValueError(f"Unknown segmentation method: {cfg.method}")

    s["cluster"] = labels.astype(int)
    s["dist"] = dists
    table = name_cohorts(s)
    return SegmentationResult(sessions=s, cluster_table=table, metadata=meta)
