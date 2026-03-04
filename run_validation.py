#!/usr/bin/env python3
"""
Standalone Validation Script

Loads a CSV, runs data quality validation rules, applies segment eligibility
filtering, and reports results.

Usage
-----
# Basic validation of a raw or engineered CSV:
python run_validation.py --input results/raw_data.csv

# Skip segment filtering (validation rules only):
python run_validation.py --input data/raw.csv --no-segment-filter

# Save filtered data to a specific path:
python run_validation.py --input data/raw.csv --output results/validated_data.csv

# Use a custom config:
python run_validation.py --input data/raw.csv --config config/local.yml

# Show which segments were excluded:
python run_validation.py --input data/raw.csv --show-excluded
"""

import sys
import argparse
import logging
import json
from pathlib import Path
from datetime import datetime

project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

import pandas as pd

from rct_forecast.config.config_manager import ConfigManager
from rct_forecast.validation.validator import ValidationManager
from rct_forecast.validation.segment_filter import SegmentFilterConfig, filter_segments, generate_excluded_pcs_report
from rct_forecast.utils.logging_utils import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate revenue data and apply segment eligibility filtering."
    )
    parser.add_argument(
        "--config", type=str, default="config/default.yml",
        help="Path to YAML config file (default: config/default.yml)",
    )
    parser.add_argument(
        "--input", type=str, required=True,
        help="Path to input CSV",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Path to save validated/filtered CSV (optional)",
    )
    parser.add_argument(
        "--no-segment-filter", action="store_true", dest="no_segment_filter",
        help="Skip segment eligibility filtering",
    )
    parser.add_argument(
        "--show-excluded", action="store_true", dest="show_excluded",
        help="Print excluded segments and reasons",
    )
    parser.add_argument(
        "--fail-on-error", action="store_true", dest="fail_on_error",
        help="Exit with code 1 if any validation rule fails",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # ── Configuration ─────────────────────────────────────────────────────
    config = ConfigManager(config_path=args.config)
    logger = setup_logging(config)
    logger.info("Validation Script")
    logger.info("  Config : %s", args.config)
    logger.info("  Input  : %s", args.input)

    # ── Load data ──────────────────────────────────────────────────────────
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        return 1

    df = pd.read_csv(input_path)
    logger.info("Loaded %d rows x %d columns", *df.shape)

    segment_col = config.get("data_source.key_columns", ["Profit Center"])[0]
    amount_col  = config.get("data_source.amount_column", "Actual")
    date_col    = config.get("data_source.date_column", "Year Period")

    # ── Data Validation ────────────────────────────────────────────────────
    validator = ValidationManager(config)
    results = validator.validate(df)

    passed = sum(1 for r in results if r.get("passed", False))
    failed = len(results) - passed
    logger.info("Validation rules: %d passed, %d failed", passed, failed)

    any_failed = False
    for result in results:
        status = "PASS" if result.get("passed") else "FAIL"
        logger.info("  [%s] %s", status, result.get("rule", result.get("name", "?")))
        if not result.get("passed"):
            any_failed = True
            if result.get("details"):
                logger.warning("       %s", result["details"])

    if any_failed and args.fail_on_error:
        logger.error("Validation failed — exiting with code 1")
        return 1

    # ── Segment Filter ─────────────────────────────────────────────────────
    df_out = df.copy()

    if not args.no_segment_filter and config.get("segment_filter.enabled", True):
        sf_cfg = SegmentFilterConfig(
            enabled=True,
            min_avg_monthly_revenue=config.get("segment_filter.min_avg_monthly_revenue", 5000.0),
            min_recent_months=config.get("segment_filter.min_recent_months", 12),
            recent_window_months=config.get("segment_filter.recent_window_months", 24),
            trailing_avg_months=config.get("segment_filter.trailing_avg_months", 6),
            exclude_list=config.get("segment_filter.exclude_list", []),
            include_list=config.get("segment_filter.include_list", []),
        )
        eligible_segments, exclusion_report = filter_segments(
            df, config=sf_cfg, segment_col=segment_col, date_col=date_col, amount_col=amount_col
        )

        total_segs = df[segment_col].nunique() if segment_col in df.columns else 0
        logger.info(
            "Segment filter: %d / %d segments eligible",
            len(eligible_segments), total_segs,
        )

        if args.show_excluded and not exclusion_report.empty:
            excluded = exclusion_report[exclusion_report.get("excluded", exclusion_report.columns[0])]
            logger.info("Excluded segments:")
            for _, row in exclusion_report.iterrows():
                logger.info("  %-40s  %s", row.get(segment_col, row.iloc[0]), row.iloc[-1])

        if segment_col in df.columns:
            df_out = df[df[segment_col].isin(eligible_segments)].copy()
            logger.info("Rows after filtering: %d  (removed %d)", len(df_out), len(df) - len(df_out))

        # Save exclusion report
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_dir = Path(config.get("output.results_path", "results"))
        results_dir.mkdir(parents=True, exist_ok=True)
        report_path = results_dir / f"excluded_segments_report_{ts}.csv"
        exclusion_report.to_csv(report_path, index=False)
        logger.info("Exclusion report: %s", report_path)

    # ── Save output ────────────────────────────────────────────────────────
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(output_path, index=False)
        logger.info("Validated data saved: %s", output_path)

    logger.info("Validation complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
