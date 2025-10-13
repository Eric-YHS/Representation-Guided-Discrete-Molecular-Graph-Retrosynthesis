#!/usr/bin/env python3
import argparse
from pathlib import Path

import pandas as pd

from eval_csv_helpers import compute_confidence, compute_accuracy


def prepare_retrobridge_df(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(csv_path)

    required = {"product", "pred", "true"}
    missing = required.difference(df.columns)
    if missing:
        cols = ", ".join(sorted(missing))
        raise ValueError(f"RetroBridge CSV missing required column(s): {cols}")

    df = df.dropna(subset=["product", "pred", "true"]).copy()
    df.reset_index(drop=True, inplace=True)
    df["group"] = df["product"]

    df = compute_confidence(df)

    group_order = (df[["group"]]
        .drop_duplicates()
        .reset_index(drop=True)
        .rename_axis("group_seq")
        .reset_index())

    df = df.merge(group_order, on="group", how="left")
    return df, group_order


def load_rc_mapping(csv_path: Path, num_groups: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    required = {"reactants>reagents>production", "is_muilti_rc"}
    missing = required.difference(df.columns)
    if missing:
        cols = ", ".join(sorted(missing))
        raise ValueError(f"RC annotation CSV missing required column(s): {cols}")

    rc_series = df["is_muilti_rc"].reset_index(drop=True)
    if len(rc_series) < num_groups:
        raise ValueError(
            "RC annotation CSV has fewer entries than RetroBridge products: "
            f"{len(rc_series)} < {num_groups}"
        )

    mapping = pd.DataFrame({
        "group_seq": range(num_groups),
        "is_muilti_rc": rc_series.iloc[:num_groups].to_numpy(),
    })
    return mapping


def evaluate_subset(
    df: pd.DataFrame,
    mapping: pd.DataFrame,
    rc_value: int,
    top: list[int],
) -> tuple[pd.DataFrame, int]:
    merged = df.merge(mapping, on="group_seq", how="inner")
    subset = merged[merged["is_muilti_rc"] == rc_value].copy()
    if subset.empty:
        return pd.DataFrame(), 0
    results = compute_accuracy(subset, top=top, scoring="confidence", verbose=False)
    return results, subset["group"].nunique()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute frequency-ranked top-k exact-match accuracy per RC flag using eval_csv_helpers logic."
        )
    )
    parser.add_argument("retrobridge_csv", type=Path, help="Path to RB_CE_results.csv")
    parser.add_argument(
        "uspto_rc_csv",
        type=Path,
        help="Path to uspto50k_test_muitirc.csv containing the is_muilti_rc flag",
    )
    parser.add_argument(
        "--topk",
        type=int,
        nargs="+",
        default=[1, 3, 5, 10],
        help="Top-k values to evaluate (default: 1 3 5 10)",
    )

    args = parser.parse_args()

    retrobridge_df, group_order = prepare_retrobridge_df(args.retrobridge_csv)
    mapping = load_rc_mapping(args.uspto_rc_csv, len(group_order))

    unmatched_groups = len(group_order) - retrobridge_df["group_seq"].nunique()
    if unmatched_groups:
        print(f"Warning: {unmatched_groups} groups without RC mapping.")

    for rc_value in (0, 1):
        results, group_count = evaluate_subset(retrobridge_df, mapping, rc_value, args.topk)
        if results.empty:
            print(f"RC={rc_value}: no matching products found.")
            continue
        print(f"\nRC={rc_value} (products={group_count})")
        print(results.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
