#!/usr/bin/env python3
"""
Generate Uni-RXN reactant *node* embeddings for USPTO-50k splits.

This script is a thin wrapper around the official Uni-RXN codebase and is meant to be run
after cloning Uni-RXN under `third_party/Uni-RXN/` (see `third_party/README.md`).

It produces the raw files expected by GRG under `embeddings/`:
  - rxn_encoded_react_nodes_uspto50k_train.pt
  - rxn_encoded_react_nodes_uspto50k_val.pt
  - (optional) rxn_encoded_react_nodes_uspto50k_test.pt

Each file is saved as `list[Tensor[num_nodes, hidden_dim]]` (one tensor per reaction).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Sequence

import pandas as pd
import torch
import yaml
from rdkit import Chem
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--unirxn_dir",
        type=Path,
        default=Path("third_party/Uni-RXN"),
        help="Path to the cloned Uni-RXN repository.",
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=Path("data/uspto50k/raw"),
        help="Directory containing uspto50k_<split>.csv files.",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default="train,val",
        help="Comma-separated split names to encode (e.g., train,val,test).",
    )
    parser.add_argument(
        "--column",
        type=str,
        default="reactants>reagents>production",
        help="CSV column name with reaction strings.",
    )
    parser.add_argument(
        "--config_dir",
        type=Path,
        default=None,
        help="Uni-RXN config directory. Defaults to <unirxn_dir>/config.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the Uni-RXN pretrained checkpoint.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("embeddings"),
        help="Output directory for torch tensors.",
    )
    parser.add_argument(
        "--split_pattern",
        type=str,
        default="uspto50k_{split}.csv",
        help="Filename pattern for each split inside dataset_dir. Use '{split}' placeholder.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run on (cuda or cpu).",
    )
    parser.add_argument(
        "--on_invalid",
        choices=["zero", "skip", "error"],
        default="zero",
        help="How to handle invalid reactant SMILES: zero (default), skip, or error.",
    )
    return parser.parse_args()


def _add_to_syspath(path: Path) -> None:
    path_str = str(path.resolve())
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


def init_unirxn_model(unirxn_dir: Path, config_dir: Path, checkpoint: Path, device: torch.device):
    _add_to_syspath(unirxn_dir)
    _add_to_syspath(unirxn_dir / "train_module")

    try:
        from easydict import EasyDict as edict  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Missing dependency 'easydict'. Install Uni-RXN dependencies first."
        ) from exc

    try:
        from train_module.Pretrain_Graph import Pretrain_Graph  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Failed to import Uni-RXN. Check that --unirxn_dir points to a valid Uni-RXN repo."
        ) from exc

    def _to_edict(obj):
        if isinstance(obj, dict):
            return edict({k: _to_edict(v) for k, v in obj.items()})
        if isinstance(obj, list):
            return [_to_edict(v) for v in obj]
        return obj

    model_cfg_path = config_dir / "model" / "pretrain_graph.yaml"
    dataset_cfg_path = config_dir / "dataset" / "pretrain.yaml"
    if not model_cfg_path.exists():
        raise FileNotFoundError(f"Missing Uni-RXN config: {model_cfg_path}")
    if not dataset_cfg_path.exists():
        raise FileNotFoundError(f"Missing Uni-RXN config: {dataset_cfg_path}")

    cfg = edict(
        {
            "model": _to_edict(yaml.safe_load(model_cfg_path.read_text(encoding="utf-8"))),
            "dataset": _to_edict(yaml.safe_load(dataset_cfg_path.read_text(encoding="utf-8"))),
        }
    )

    model = Pretrain_Graph(cfg, stage="inference")
    model = model.load_from_checkpoint(str(checkpoint))
    model = model.to(device)
    model.eval()
    return model


def encode_reactant_nodes(model, reactant_smiles: str, device: torch.device) -> torch.Tensor:
    mol = Chem.MolFromSmiles(reactant_smiles)
    if mol is None:
        raise ValueError(f"Failed to parse reactant SMILES: {reactant_smiles}")
    with torch.no_grad():
        react_fp, _ = model.generate_reactant_fp(mol, device)
    # react_fp shape: (1, 1 + node_num, hidden_dim); drop CLS at index 0
    nodes = react_fp[0, 1:, :].detach().cpu()
    if nodes.numel() == 0:
        raise RuntimeError(f"Empty node embedding for reactant SMILES: {reactant_smiles}")
    return nodes


def encode_split(
    model,
    csv_path: Path,
    column: str,
    device: torch.device,
    on_invalid: str,
) -> List[torch.Tensor]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV file: {csv_path}")

    df = pd.read_csv(csv_path)
    reactions: Sequence[str] = df[column].tolist()
    outputs: List[torch.Tensor] = []

    dummy_nodes: torch.Tensor | None = None

    for idx, rxn in enumerate(tqdm(reactions, desc=f"encode_{csv_path.stem}", unit="rxn")):
        parts = str(rxn).split(">")
        if not parts:
            raise ValueError(f"Unexpected reaction format at idx={idx}: {rxn!r}")
        reactant_smiles = parts[0]

        try:
            nodes = encode_reactant_nodes(model, reactant_smiles, device)
        except Exception as exc:
            if on_invalid == "error":
                raise
            if on_invalid == "skip":
                continue

            # on_invalid == "zero"
            if dummy_nodes is None:
                dummy_nodes = encode_reactant_nodes(model, "CC", device)
            nodes = torch.zeros_like(dummy_nodes)

        outputs.append(nodes)

    if on_invalid != "skip" and len(outputs) != len(reactions):
        raise RuntimeError(
            f"Split {csv_path.stem}: encoded {len(outputs)} samples, expected {len(reactions)}."
        )
    return outputs


def main() -> None:
    args = parse_args()

    unirxn_dir = args.unirxn_dir.resolve()
    config_dir = (args.config_dir or (unirxn_dir / "config")).resolve()
    device = torch.device(args.device)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = init_unirxn_model(unirxn_dir, config_dir, args.checkpoint, device)

    split_names = [split.strip() for split in args.splits.split(",") if split.strip()]
    for split in split_names:
        csv_filename = args.split_pattern.format(split=split)
        csv_path = args.dataset_dir / csv_filename
        outputs = encode_split(model, csv_path, args.column, device, args.on_invalid)

        out_path = args.output_dir / f"rxn_encoded_react_nodes_uspto50k_{split}.pt"
        torch.save(outputs, out_path)
        print(f"Saved {out_path} ({len(outputs)} samples).")


if __name__ == "__main__":
    main()

