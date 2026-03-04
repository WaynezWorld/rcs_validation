"""
Segment eligibility filter — decides which segments are forecast-worthy.

Applied *after* data loading + aggregation but *before* the model-training loop.
Returns a filtered list of segment values and a provenance DataFrame documenting
every exclusion reason.

Rules (all configurable via ``segment_filter`` config block):
  1. **min_avg_monthly_revenue** — exclude segments whose average monthly
     revenue over the full history is below a dollar threshold.
  2. **min_recent_months** — exclude segments that do not have at least N
     months of data within the most recent M months (``recent_window_months``).
  3. **exclude_list** / **include_list** — explicit segment-level overrides.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Config dataclass ──────────────────────────────────────────────
@dataclass
class SegmentFilterConfig:
    """Parameters for the segment eligibility filter."""

    enabled: bool = True
    min_avg_monthly_revenue: float = 5_000.0
    min_recent_months: int = 12
    recent_window_months: int = 24
    trailing_avg_months: int = 6
    exclude_list: List[str] = field(default_factory=list)
    include_list: List[str] = field(default_factory=list)  # empty = include all

    @classmethod
    def from_config(cls, config: Any) -> "SegmentFilterConfig":
        """Build from a ConfigManager (dot-key) or plain dict."""
        get = getattr(config, "get", None)
        if get is None:
            get = lambda key, default=None: config.get(key, default)  # noqa: E731

        return cls(
            enabled=get("segment_filter.enabled", True),
            min_avg_monthly_revenue=float(
                get("segment_filter.min_avg_monthly_revenue", 5_000.0)
            ),
            min_recent_months=int(
                get("segment_filter.min_recent_months", 12)
            ),
            recent_window_months=int(
                get("segment_filter.recent_window_months", 24)
            ),
            trailing_avg_months=int(
                get("segment_filter.trailing_avg_months", 6)
            ),
            exclude_list=get("segment_filter.exclude_list", []) or [],
            include_list=get("segment_filter.include_list", []) or [],
        )


# ── Main filter function ─────────────────────────────────────────
def filter_segments(
    df: pd.DataFrame,
    segment_column: str,
    amount_column: str,
    date_column: str,
    cfg: SegmentFilterConfig,
) -> tuple[list[str], pd.DataFrame]:
    """
    Filter segment values based on eligibility rules.

    Parameters
    ----------
    df : pd.DataFrame
        The *aggregated-to-monthly* data (one row per segment per month).
    segment_column : str
        Column identifying the segment (e.g. ``PC Lvl 3``).
    amount_column : str
        Column containing the revenue amount (e.g. ``Actual``).
    date_column : str
        Column containing the date (must be parseable as datetime).
    cfg : SegmentFilterConfig
        Configuration for the filter rules.

    Returns
    -------
    eligible : list[str]
        Segment values that passed all rules.
    provenance : pd.DataFrame
        One row per segment with columns:
        ``segment``, ``eligible``, ``reason``,
        ``avg_monthly_revenue``, ``recent_months``, ``total_months``.
    """
    if not cfg.enabled:
        all_segments = df[segment_column].dropna().astype(str).unique().tolist()
        prov = pd.DataFrame(
            {
                "segment": all_segments,
                "eligible": True,
                "reason": "filter_disabled",
                "avg_monthly_revenue": np.nan,
                "recent_months": np.nan,
                "total_months": np.nan,
            }
        )
        logger.info("Segment filter disabled - all %d segments eligible", len(all_segments))
        return all_segments, prov

    work = df[[segment_column, date_column, amount_column]].copy()
    work[segment_column] = work[segment_column].astype(str)
    work[date_column] = pd.to_datetime(work[date_column])
    work[amount_column] = pd.to_numeric(work[amount_column], errors="coerce")

    # ── Per-segment stats ─────────────────────────────────────────
    seg_stats = (
        work.groupby(segment_column)
        .agg(
            total_revenue=(amount_column, "sum"),
            total_months=(date_column, "nunique"),
            max_date=(date_column, "max"),
            min_date=(date_column, "min"),
        )
        .reset_index()
    )
    seg_stats["avg_monthly_revenue"] = (
        seg_stats["total_revenue"] / seg_stats["total_months"].replace(0, np.nan)
    )

    # Recent-months count: how many months **with positive revenue** in the
    # last ``recent_window_months``.  Months that exist in the data but carry
    # zero (or negative) revenue do not count — a segment that stopped
    # billing should not appear "active" just because placeholder rows exist.
    max_global_date = work[date_column].max()
    recent_cutoff = max_global_date - pd.DateOffset(months=cfg.recent_window_months)
    recent_positive = work[
        (work[date_column] >= recent_cutoff) & (work[amount_column] > 0)
    ]
    recent_counts = (
        recent_positive
        .groupby(segment_column)[date_column]
        .nunique()
        .reset_index()
        .rename(columns={date_column: "recent_months"})
    )
    seg_stats = seg_stats.merge(recent_counts, on=segment_column, how="left")
    seg_stats["recent_months"] = seg_stats["recent_months"].fillna(0).astype(int)

    # Recent average monthly revenue (trailing window, positive-revenue months only).
    # Uses a shorter trailing window (``trailing_avg_months``, default 6) to
    # detect segments that collapsed recently even if the 24-month window avg
    # is still high.
    trailing_cutoff = max_global_date - pd.DateOffset(months=cfg.trailing_avg_months)
    trailing_positive = work[
        (work[date_column] > trailing_cutoff) & (work[amount_column] > 0)
    ]
    trailing_avg = (
        trailing_positive
        .groupby(segment_column)[amount_column]
        .mean()
        .reset_index()
        .rename(columns={amount_column: "recent_avg_monthly_revenue"})
    )
    seg_stats = seg_stats.merge(trailing_avg, on=segment_column, how="left")
    seg_stats["recent_avg_monthly_revenue"] = seg_stats["recent_avg_monthly_revenue"].fillna(0.0)

    # ── Apply rules ───────────────────────────────────────────────
    reasons: Dict[str, List[str]] = {s: [] for s in seg_stats[segment_column]}

    # Rule 1a: minimum average monthly revenue (full history)
    for _, row in seg_stats.iterrows():
        seg = row[segment_column]
        if row["avg_monthly_revenue"] < cfg.min_avg_monthly_revenue:
            reasons[seg].append(
                f"avg_monthly_revenue=${row['avg_monthly_revenue']:,.0f} "
                f"< ${cfg.min_avg_monthly_revenue:,.0f} threshold"
            )

    # Rule 1b: minimum average monthly revenue (trailing window only).
    # Catches segments that were historically large but have recently collapsed.
    for _, row in seg_stats.iterrows():
        seg = row[segment_column]
        if row["recent_avg_monthly_revenue"] < cfg.min_avg_monthly_revenue:
            # Don't duplicate if already caught by Rule 1a
            already_has_avg_reason = any(
                "avg_monthly_revenue" in r for r in reasons[seg]
            )
            if not already_has_avg_reason:
                reasons[seg].append(
                    f"recent_avg_monthly_revenue=${row['recent_avg_monthly_revenue']:,.0f} "
                    f"< ${cfg.min_avg_monthly_revenue:,.0f} threshold "
                    f"(trailing {cfg.trailing_avg_months}mo)"
                )

    # Rule 2: minimum recent months
    for _, row in seg_stats.iterrows():
        seg = row[segment_column]
        if row["recent_months"] < cfg.min_recent_months:
            reasons[seg].append(
                f"recent_months={row['recent_months']} "
                f"< {cfg.min_recent_months} in last {cfg.recent_window_months}mo window"
            )

    # Rule 3: explicit exclude list
    for seg in cfg.exclude_list:
        seg_str = str(seg)
        if seg_str in reasons:
            reasons[seg_str].append("in explicit exclude_list")

    # Rule 4: explicit include list (if non-empty, everything NOT on the list is excluded)
    if cfg.include_list:
        include_set = set(str(s) for s in cfg.include_list)
        for seg in reasons:
            if seg not in include_set:
                reasons[seg].append("not in explicit include_list")

    # ── Build provenance ──────────────────────────────────────────
    provenance_rows = []
    for _, row in seg_stats.iterrows():
        seg = row[segment_column]
        reason_list = reasons.get(seg, [])
        provenance_rows.append(
            {
                "segment": seg,
                "eligible": len(reason_list) == 0,
                "reason": "; ".join(reason_list) if reason_list else "passed_all_rules",
                "avg_monthly_revenue": row["avg_monthly_revenue"],
                "recent_avg_monthly_revenue": row["recent_avg_monthly_revenue"],
                "recent_months": int(row["recent_months"]),
                "total_months": int(row["total_months"]),
            }
        )

    provenance = pd.DataFrame(provenance_rows)
    eligible = provenance[provenance["eligible"]]["segment"].tolist()
    excluded = provenance[~provenance["eligible"]]

    # ── Logging ───────────────────────────────────────────────────
    logger.info(
        "Segment filter: %d eligible, %d excluded out of %d total",
        len(eligible),
        len(excluded),
        len(provenance),
    )
    for _, row in excluded.iterrows():
        logger.info(
            "  EXCLUDED %-45s | %s",
            row["segment"],
            row["reason"],
        )

    return eligible, provenance


# ── Excluded PCs report ───────────────────────────────────────────
def generate_excluded_pcs_report(
    provenance: pd.DataFrame,
    output_path: str | Path,
) -> str:
    """
    Generate a human-readable Markdown report of excluded PCs and why.

    Parameters
    ----------
    provenance : pd.DataFrame
        The provenance DataFrame returned by ``filter_segments()``.
    output_path : str or Path
        File path to write the report to (.md).

    Returns
    -------
    str
        The absolute path to the written report file.
    """
    from pathlib import Path as _Path

    output_path = _Path(output_path)
    excluded = provenance[~provenance["eligible"]].copy()
    eligible = provenance[provenance["eligible"]].copy()

    lines: list[str] = []
    lines.append("# Excluded PCs Report")
    lines.append("")
    lines.append(f"**Generated:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"| Metric | Count |")
    lines.append(f"|--------|-------|")
    lines.append(f"| Total segments evaluated | {len(provenance)} |")
    lines.append(f"| Eligible (included in forecast) | {len(eligible)} |")
    lines.append(f"| **Excluded** | **{len(excluded)}** |")
    lines.append("")

    if len(excluded) == 0:
        lines.append("No segments were excluded. All segments met eligibility criteria.")
    else:
        lines.append("## Excluded PCs Detail")
        lines.append("")
        lines.append(
            "| # | PC (Segment) | Avg Monthly Revenue | Recent Avg Revenue | Recent Months | Total Months | Reason(s) |"
        )
        lines.append(
            "|---|-------------|--------------------:|-------------------:|:-------------:|:------------:|-----------|"
        )
        excluded_sorted = excluded.sort_values("avg_monthly_revenue", ascending=True)
        for i, (_, row) in enumerate(excluded_sorted.iterrows(), 1):
            rev = f"${row['avg_monthly_revenue']:,.0f}"
            recent_rev = f"${row['recent_avg_monthly_revenue']:,.0f}" if pd.notna(row.get('recent_avg_monthly_revenue')) else 'N/A'
            lines.append(
                f"| {i} | {row['segment']} | {rev} | {recent_rev} | {row['recent_months']} "
                f"| {row['total_months']} | {row['reason']} |"
            )

        lines.append("")
        lines.append("## Exclusion Rules Applied")
        lines.append("")
        # Tally reasons
        reason_counts: dict[str, int] = {}
        for _, row in excluded.iterrows():
            for part in str(row["reason"]).split("; "):
                tag = part.split("=")[0].split("$")[0].strip()
                if "avg_monthly_revenue" in tag and "recent" not in tag:
                    tag = "Below minimum average monthly revenue"
                elif "recent_avg_monthly_revenue" in tag:
                    tag = "Recent average revenue below minimum"
                elif "recent_months" in tag:
                    tag = "Insufficient recent data history"
                elif "exclude_list" in tag:
                    tag = "Explicit exclude list"
                elif "include_list" in tag:
                    tag = "Not on explicit include list"
                reason_counts[tag] = reason_counts.get(tag, 0) + 1
        for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
            lines.append(f"- **{reason}**: {count} segment(s)")

    lines.append("")
    lines.append("## Eligible PCs (for reference)")
    lines.append("")
    if len(eligible) > 0:
        lines.append(
            "| # | PC (Segment) | Avg Monthly Revenue | Recent Avg Revenue | Recent Months | Total Months |"
        )
        lines.append(
            "|---|-------------|--------------------:|-------------------:|:-------------:|:------------:|"
        )
        eligible_sorted = eligible.sort_values("avg_monthly_revenue", ascending=False)
        for i, (_, row) in enumerate(eligible_sorted.iterrows(), 1):
            rev = f"${row['avg_monthly_revenue']:,.0f}"
            recent_rev = f"${row['recent_avg_monthly_revenue']:,.0f}" if pd.notna(row.get('recent_avg_monthly_revenue')) else 'N/A'
            lines.append(
                f"| {i} | {row['segment']} | {rev} | {recent_rev} | {row['recent_months']} "
                f"| {row['total_months']} |"
            )
    lines.append("")

    report_text = "\n".join(lines)
    output_path.write_text(report_text, encoding="utf-8")
    logger.info("Excluded PCs report saved to: %s", output_path)
    return str(output_path.resolve())
