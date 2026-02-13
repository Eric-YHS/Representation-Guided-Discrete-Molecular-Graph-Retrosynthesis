#!/usr/bin/env python
"""
Load node features extracted from a base model and a REPA model, apply PCA (256->50),
then run t-SNE (2D or 3D) to visualize base vs. REPA.
"""
import argparse
import os
import random
from typing import Dict, Tuple, Optional, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def parse_args():
    parser = argparse.ArgumentParser(description="t-SNE visualisation of layer-4 node features (base vs REPA)")
    parser.add_argument("--base_feats", type=str, required=True, help="Path to base features .pt file.")
    parser.add_argument("--repa_feats", type=str, required=True, help="Path to REPA features .pt file.")
    parser.add_argument("--time_key", type=str, default="t350", choices=["t0", "t350", "t500"], help="Which timestep key to use.")
    parser.add_argument("--classes", type=str, default="", help="Comma-separated class ids to keep (e.g., '1,2,3').")
    parser.add_argument("--max_nodes_per_class", type=int, default=None, help="Max nodes per class (default: keep all).")
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dim", type=int, default=3, choices=[2, 3], help="t-SNE output dimensionality (2 or 3).")
    parser.add_argument("--output", type=str, default="reports/fig_tsne_layer4_t350_base_repa.png")
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_feats(path: str, time_key: str) -> Tuple[np.ndarray, np.ndarray]:
    data: Dict = torch.load(path, map_location="cpu")
    if time_key not in data:
        raise KeyError(f"{time_key} not found in {list(data.keys())}")
    feats = data[time_key]["features"]
    classes = data[time_key]["class"]
    return feats.float().numpy(), classes.long().numpy()


def subset_by_class(
    feats: np.ndarray,
    labels: np.ndarray,
    keep_classes: Optional[List[int]],
    max_per_class: Optional[int],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    selected_idx: List[np.ndarray] = []
    unique_cls = np.unique(labels)
    if keep_classes:
        unique_cls = np.array([c for c in unique_cls if c in keep_classes])
    for cls in unique_cls:
        cls_mask = labels == cls
        idx = np.nonzero(cls_mask)[0]
        if max_per_class is not None and len(idx) > max_per_class:
            idx = rng.choice(idx, size=max_per_class, replace=False)
        selected_idx.append(idx)
    if not selected_idx:
        return feats[:0], labels[:0]
    selected_idx = np.concatenate(selected_idx)
    return feats[selected_idx], labels[selected_idx]


def run_tsne(feats: np.ndarray, seed: int, perplexity: float, dim: int) -> np.ndarray:
    # PCA to 50 dims first for stability.
    pca = PCA(n_components=min(50, feats.shape[1]))
    feats_50 = pca.fit_transform(feats)
    tsne = TSNE(
        n_components=dim,
        perplexity=min(perplexity, max(5, feats_50.shape[0] // 10)),
        random_state=seed,
        init="pca",
        learning_rate="auto",
    )
    return tsne.fit_transform(feats_50)


def plot_side_by_side(
    z_base: np.ndarray,
    y_base: np.ndarray,
    z_repa: np.ndarray,
    y_repa: np.ndarray,
    output: str,
    dim: int,
):
    classes = np.unique(np.concatenate([y_base, y_repa]))
    cmap = plt.colormaps.get_cmap("tab10")
    color_map = {cls: cmap(i % 10) for i, cls in enumerate(classes)}

    if dim == 3:
        # 3D: use plot() instead of scatter() for broader mpl_toolkits compatibility.
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        fig = plt.figure(figsize=(12, 6))
        ax1 = fig.add_subplot(121, projection="3d")
        ax2 = fig.add_subplot(122, projection="3d")

        for cls in classes:
            mask = y_base == cls
            if mask.any():
                xs, ys, zs = z_base[mask, 0], z_base[mask, 1], z_base[mask, 2]
                ax1.plot(xs, ys, zs, linestyle="", marker="o", markersize=2,
                         color=color_map[cls], alpha=0.8, label=str(cls))
        ax1.set_title("(a) RetroBridge base")
        ax1.set_xticks([])
        ax1.set_yticks([])
        ax1.set_zticks([])

        for cls in classes:
            mask = y_repa == cls
            if mask.any():
                xs, ys, zs = z_repa[mask, 0], z_repa[mask, 1], z_repa[mask, 2]
                ax2.plot(xs, ys, zs, linestyle="", marker="o", markersize=2,
                         color=color_map[cls], alpha=0.8, label=str(cls))
        ax2.set_title("(b) RetroBridge + REPA")
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.set_zticks([])

        handles, labels = ax1.get_legend_handles_labels()
        if not handles:
            handles, labels = ax2.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=min(len(classes), 10), frameon=False)
        plt.tight_layout()
    else:
        # 2D (use the first two components).
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

        for cls in classes:
            mask = y_base == cls
            if mask.any():
                ax1.scatter(z_base[mask, 0], z_base[mask, 1],
                            color=color_map[cls], s=6, alpha=0.7, label=str(cls))
        ax1.set_title("(a) RetroBridge base")
        ax1.set_xticks([])
        ax1.set_yticks([])

        for cls in classes:
            mask = y_repa == cls
            if mask.any():
                ax2.scatter(z_repa[mask, 0], z_repa[mask, 1],
                            color=color_map[cls], s=6, alpha=0.7, label=str(cls))
        ax2.set_title("(b) RetroBridge + REPA")
        ax2.set_xticks([])
        ax2.set_yticks([])

        handles, labels = ax1.get_legend_handles_labels()
        if not handles:
            handles, labels = ax2.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=min(len(classes), 10), frameon=False)
        plt.tight_layout()

    out_dir = os.path.dirname(output) or "."
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(output, dpi=300, bbox_inches="tight")
    print(f"Saved figure to {output}")


def main():
    args = parse_args()
    set_seed(args.seed)

    keep_classes = [int(x) for x in args.classes.split(",") if x.strip()] if args.classes else None
    feats_base, cls_base = load_feats(args.base_feats, args.time_key)
    feats_repa, cls_repa = load_feats(args.repa_feats, args.time_key)

    feats_base, cls_base = subset_by_class(
        feats_base, cls_base, keep_classes, args.max_nodes_per_class, seed=args.seed
    )
    feats_repa, cls_repa = subset_by_class(
        feats_repa, cls_repa, keep_classes, args.max_nodes_per_class, seed=args.seed + 1
    )

    print(f"base: {feats_base.shape[0]} nodes, classes={np.unique(cls_base)}")
    print(f"REPA: {feats_repa.shape[0]} nodes, classes={np.unique(cls_repa)}")

    z_base = run_tsne(feats_base, seed=args.seed, perplexity=args.perplexity, dim=args.dim)
    z_repa = run_tsne(feats_repa, seed=args.seed, perplexity=args.perplexity, dim=args.dim)

    plot_side_by_side(z_base, cls_base, z_repa, cls_repa, args.output, dim=args.dim)


if __name__ == "__main__":
    main()

