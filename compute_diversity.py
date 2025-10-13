#!/usr/bin/env python3
"""Compute diversity of predicted reactants per product from RetroBridge CSV outputs."""

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculates the average number of unique predicted reactant sets per product "
            "given a RetroBridge sampling CSV."
        )
    )
    parser.add_argument(
        "csv_path",
        type=Path,
        help="Path to the samples_reranked CSV file."
    )
    parser.add_argument(
        "--group-cols",
        default="product",
        help=(
            "Comma-separated column names used to group rows that belong to the same product. "
            "Default is 'product'. For trajectory-wise aggregation, use 'trajectory_index'."
        ),
    )
    parser.add_argument(
        "--pred-col",
        default="pred",
        help="Column containing the predicted reactant sets (default: 'pred').",
    )
    return parser.parse_args()


def compute_diversity(csv_path: Path, group_cols: list[str], pred_col: str) -> dict[str, float]:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required_cols = set(group_cols + [pred_col])
    missing = required_cols.difference(df.columns)
    if missing:
        missing_cols = ", ".join(sorted(missing))
        raise ValueError(f"Missing required column(s) in CSV: {missing_cols}")

    # Count distinct reactant predictions for each product-level group.
    unique_counts = df.groupby(group_cols)[pred_col].nunique()

    counts = df.groupby(group_cols).size()

    return {
        "groups": int(len(unique_counts)),
        "average_diversity": float(unique_counts.mean()),
        "median_diversity": float(unique_counts.median()),
        "min_diversity": float(unique_counts.min()),
        "max_diversity": float(unique_counts.max()),
        "average_samples_per_group": float(counts.mean()),
    }


def main() -> None:
    args = parse_args()
    group_cols = [col.strip() for col in args.group_cols.split(",") if col.strip()]
    if not group_cols:
        raise ValueError("At least one grouping column must be provided via --group-cols.")

    metrics = compute_diversity(args.csv_path, group_cols, args.pred_col)

    print(f"Analyzed groups: {metrics['groups']}")
    print(f"Average unique reactant sets per group: {metrics['average_diversity']:.4f}")
    print(f"Median unique reactant sets per group: {metrics['median_diversity']:.4f}")
    print(f"Min unique reactant sets per group: {metrics['min_diversity']:.4f}")
    print(f"Max unique reactant sets per group: {metrics['max_diversity']:.4f}")
    print(f"Average samples per group: {metrics['average_samples_per_group']:.2f}")


if __name__ == "__main__":
    main()
