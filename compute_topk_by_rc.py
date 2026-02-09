import argparse
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd

from evaluate_topk import (
    DEFAULT_TOPK,
    ensure_canonical_columns,
    prepare_dataframe,
    compute_topk,
)


def load_rc_mapping(mapping_path: Path) -> pd.DataFrame:
    """从映射文件中读取 is_muilti_rc 标签，并生成按行顺序编号的 product_index。"""
    df = pd.read_csv(mapping_path)
    if 'is_muilti_rc' not in df.columns:
        raise ValueError('映射文件缺少 is_muilti_rc 列。')

    rc_series = pd.to_numeric(df['is_muilti_rc'], errors='coerce')
    if rc_series.isna().any():
        invalid_count = int(rc_series.isna().sum())
        raise ValueError(f'is_muilti_rc 列存在 {invalid_count} 个无法转换的值，请检查输入。')

    mapping = pd.DataFrame(
        {
            'product_index': range(len(rc_series)),
            'is_muilti_rc': rc_series.astype(int).tolist(),
        }
    )
    return mapping


def evaluate_single_file(
    csv_path: Path,
    rc_mapping: pd.DataFrame,
    topk: Iterable[int],
) -> List[Dict[str, object]]:
    """对单个预测结果 CSV，按 RC 标签分组计算 Top-K 准确率。"""
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"文件 {csv_path} 为空")

    ensure_canonical_columns(df)
    product_order = (
        df[['product']]
        .drop_duplicates()
        .reset_index(drop=True)
        .assign(product_index=lambda frame: frame.index)
    )

    if len(product_order) != len(rc_mapping):
        min_len = min(len(product_order), len(rc_mapping))
        if len(product_order) > len(rc_mapping):
            print(
                f"警告: {csv_path.name} 中的产物数量 {len(product_order)} 超过映射覆盖 {len(rc_mapping)}，"
                f"仅对前 {min_len} 个产物计算 RC。"
            )
            product_order = product_order.iloc[:min_len].copy()
        else:
            print(
                f"警告: 映射文件仅提供 {len(rc_mapping)} 个 RC 标签，"
                f"{csv_path.name} 仅前 {min_len} 个产物会参与计算。"
            )
            rc_mapping = rc_mapping.iloc[:min_len].copy()

    valid_products = set(product_order['product'])
    df = df[df['product'].isin(valid_products)].copy()

    df = df.merge(product_order, on='product', how='left')
    df = df.merge(rc_mapping, on='product_index', how='left')

    missing_products = df['is_muilti_rc'].isna().sum()
    if missing_products:
        unique_missing = df.loc[df['is_muilti_rc'].isna(), 'product'].nunique()
        raise ValueError(
            f"顺序对齐后仍有 {unique_missing} 个产物缺少 RC 标签，请检查输入。"
        )

    df['is_muilti_rc'] = df['is_muilti_rc'].astype(int)

    results: List[Dict[str, object]] = []
    for rc_value in sorted(df['is_muilti_rc'].unique()):
        df_rc = df.loc[df['is_muilti_rc'] == rc_value].copy()
        if df_rc.empty:
            continue

        df_sorted, total_products, ground_truths = prepare_dataframe(
            df_rc,
            'frequency',
            ascending=False,
        )
        report = compute_topk(df_sorted, list(topk), total_products, ground_truths)
        for entry in report:
            results.append(
                {
                    'csv_file': csv_path.name,
                    'rc_label': rc_value,
                    'top_k': entry['top_k'],
                    'hits': entry['hits'],
                    'total_products': entry['total'],
                    'accuracy': entry['accuracy'],
                }
            )

        print(f"\n文件 {csv_path.name} | RC={rc_value} | 产物数: {total_products}")
        for entry in report:
            print(
                f"Top-{entry['top_k']:<3} : hits={entry['hits']:<5} "
                f"total={entry['total']:<5} accuracy={entry['accuracy']:.2f}%"
            )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            '基于 evaluate_topk.py 按 is_muilti_rc 分组，使用频率排序计算 Top-K 准确率。'
        )
    )
    # RC 映射文件（单个）
    parser.add_argument(
        '--mapping',
        type=Path,
        required=True,
        help='RC 映射文件 CSV，需包含 is_muilti_rc 列。',
    )
    # 要评估的预测结果 CSV（一个或多个）
    parser.add_argument(
        'csv_files',
        type=Path,
        nargs='+',
        help='待评估的预测结果 CSV（一个或多个）。',
    )
    parser.add_argument(
        '--topk',
        type=int,
        nargs='+',
        default=DEFAULT_TOPK,
        help=f'要评估的 Top-K 列表，默认 {DEFAULT_TOPK}。',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=None,
        help='（可选）将按 RC 汇总的结果写入该 CSV 文件。',
    )

    args = parser.parse_args()

    rc_mapping = load_rc_mapping(args.mapping)
    if rc_mapping.empty:
        raise ValueError('RC 映射结果为空，请检查输入数据。')

    print(
        f"已加载 {len(rc_mapping)} 个带 RC 标签的产物，开始评估..."
    )

    aggregated: List[Dict[str, object]] = []
    for csv_path in args.csv_files:
        print(f"\n===== 处理 {csv_path.name} =====")
        file_results = evaluate_single_file(csv_path, rc_mapping, args.topk)
        aggregated.extend(file_results)

    if args.output and aggregated:
        output_df = pd.DataFrame(aggregated)
        output_df.to_csv(args.output, index=False)
        print(f"\n结果已写入 {args.output}")


if __name__ == '__main__':
    main()

