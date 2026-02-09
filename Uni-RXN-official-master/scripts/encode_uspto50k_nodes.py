#!/usr/bin/env python3
"""Encode USPTO-50k products into per-node embeddings using the Uni-RXN pretrained model."""

import argparse
import sys
from pathlib import Path
from typing import List, Sequence

import pandas as pd
import torch
import yaml
from easydict import EasyDict as edict
from rdkit import Chem
from tqdm import tqdm
from yaml import Loader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
TRAIN_MODULE_DIR = ROOT_DIR / "train_module"
if str(TRAIN_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_MODULE_DIR))

from train_module.Pretrain_Graph import Pretrain_Graph  # type: ignore  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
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
        help="Comma-separated split names to encode.",
    )
    parser.add_argument(
        "--column",
        type=str,
        default="reactants>reagents>production",
        help="CSV column name with reaction strings.",
    )
    parser.add_argument(
        "--config_path",
        type=Path,
        default=Path("config"),
        help="Config directory (expects model/pretrain_graph.yaml etc.).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("uni_rxn_base.ckpt"),
        help="Path to pretrained checkpoint.",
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
        help="Filename pattern for each split inside dataset_dir. "
             "Use '{split}' placeholder, e.g. 'uspto50k_{split}_unirxnfp.csv'.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run on (cuda or cpu).",
    )
    return parser.parse_args()


def _to_edict(obj):
    if isinstance(obj, dict):
        return edict({k: _to_edict(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_edict(v) for v in obj]
    return obj


def init_model(config_path: Path, checkpoint: Path, device: torch.device) -> Pretrain_Graph:
    cfg = edict({
        "model": _to_edict(yaml.load((config_path / "model" / "pretrain_graph.yaml").open("r"), Loader=Loader)),
        "dataset": _to_edict(yaml.load((config_path / "dataset" / "pretrain.yaml").open("r"), Loader=Loader)),
    })
    model = Pretrain_Graph(cfg, stage="inference")
    model = model.load_from_checkpoint(str(checkpoint))
    model = model.to(device)
    model.eval()
    return model


def encode_product_nodes(model: Pretrain_Graph, smiles: str, device: torch.device) -> torch.Tensor:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Failed to parse product SMILES: {smiles}")
    with torch.no_grad():
        prod_fp, _ = model.generate_product_fp(mol, device)
    # prod_fp shape: (1, 1 + node_num, hidden_dim); drop CLS at index 0
    nodes = prod_fp[0, 1:, :].cpu()
    if nodes.numel() == 0:
        raise RuntimeError(f"Empty node embedding for product SMILES: {smiles}")
    return nodes


def encode_split(
    model: Pretrain_Graph,
    dataset_path: Path,
    column: str,
    device: torch.device,
) -> List[torch.Tensor]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing CSV file: {dataset_path}")

    df = pd.read_csv(dataset_path)
    reactions: Sequence[str] = df[column].tolist()
    outputs: List[torch.Tensor] = []

    for idx, rxn in enumerate(tqdm(reactions, desc=f"encode_{dataset_path.stem}", unit="rxn")):
        try:
            product_smiles = rxn.split(">")[2]
        except Exception as exc:
            raise ValueError(f"Unexpected reaction format at idx={idx}: {rxn}") from exc
        nodes = encode_product_nodes(model, product_smiles, device)
        outputs.append(nodes)

    if len(outputs) != len(reactions):
        raise RuntimeError(
            f"Split {dataset_path.stem}: encoded {len(outputs)} samples, expected {len(reactions)}."
        )
    return outputs


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    model = init_model(args.config_path, args.checkpoint, device)

    split_names = [split.strip() for split in args.splits.split(",") if split.strip()]
    for split in split_names:
        csv_filename = args.split_pattern.format(split=split)
        csv_path = args.dataset_dir / csv_filename
        outputs = encode_split(model, csv_path, args.column, device)

        out_path = args.output_dir / f"rxn_encoded_prod_nodes_uspto50k_{split}.pt"
        torch.save(outputs, out_path)
        print(f"Saved {out_path} ({len(outputs)} samples).")


if __name__ == "__main__":
    main()
