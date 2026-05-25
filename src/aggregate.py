"""Aggregation helpers: KPIs, topic × sentiment cross-tables, alerts."""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd


def aggregate_results(df: pd.DataFrame) -> pd.DataFrame:
    """Return topic-level aggregated stats."""
    agg = (
        df.groupby("topic_label")
        .agg(
            review_count=("review_id", "count"),
            positive_count=("sentiment_label", lambda x: (x == "positive").sum()),
            neutral_count=("sentiment_label", lambda x: (x == "neutral").sum()),
            negative_count=("sentiment_label", lambda x: (x == "negative").sum()),
            avg_sentiment_score=("sentiment_score", "mean"),
            keywords=("topic_keywords", "first"),
        )
        .reset_index()
    )
    agg["positive_pct"] = (agg["positive_count"] / agg["review_count"] * 100).round(1)
    agg["negative_pct"] = (agg["negative_count"] / agg["review_count"] * 100).round(1)
    return agg.sort_values("review_count", ascending=False).reset_index(drop=True)


def compute_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Return top-level KPI dict for the dashboard."""
    total = len(df)
    if total == 0:
        return {"total": 0, "positive_pct": 0, "negative_pct": 0,
                "top_topic": "N/A", "avg_rating": None}

    pos_pct = (df["sentiment_label"] == "positive").sum() / total * 100
    neg_pct = (df["sentiment_label"] == "negative").sum() / total * 100

    top_topic = "N/A"
    if "topic_label" in df.columns:
        vc = df["topic_label"].value_counts()
        if len(vc):
            top_topic = str(vc.index[0])[:25]

    avg_rating: float | None = None
    if "rating" in df.columns:
        valid = pd.to_numeric(df["rating"], errors="coerce").dropna()
        if len(valid):
            avg_rating = round(float(valid.mean()), 2)

    return {
        "total": total,
        "positive_pct": round(pos_pct, 1),
        "negative_pct": round(neg_pct, 1),
        "top_topic": top_topic,
        "avg_rating": avg_rating,
    }


def get_alert_topics(df: pd.DataFrame, threshold: float = 0.40) -> pd.DataFrame:
    """Return topics whose negative-sentiment ratio exceeds the threshold."""
    agg = aggregate_results(df)
    return agg[agg["negative_pct"] / 100 > threshold].copy()


def get_representative_quotes(
    df: pd.DataFrame,
    topic_label: str,
    sentiment: str,
    n: int = 5,
) -> list[str]:
    """Return up to n representative review texts for a given topic+sentiment cell."""
    mask = (df["topic_label"] == topic_label) & (df["sentiment_label"] == sentiment)
    subset = df[mask].nlargest(n, "sentiment_score") if sentiment == "positive" else \
             df[mask].nsmallest(n, "sentiment_score")
    return subset["text"].tolist()
