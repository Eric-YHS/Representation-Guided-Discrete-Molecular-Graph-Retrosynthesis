#!/usr/bin/env python3
"""Convert USPTO-50k-cluster splits into 512-d embeddings with the Uni-RXN pretrained model."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
TRAIN_MODULE_DIR = ROOT_DIR / 'train_module'
if str(TRAIN_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_MODULE_DIR))

try:
    from train_module.Pretrain_Graph import Pretrain_Graph  # type: ignore
except ModuleNotFoundError:
    from Pretrain_Graph import Pretrain_Graph  # fallback when train_module lacks __init__

try:
    from rxnmapper import RXNMapper
except ImportError:  # rxnmapper is optional when atom maps already exist
    RXNMapper = None  # type: ignore

ReactionRecord = Dict[str, str]



def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=Path("RARB datasets/USPTO-50k-cluster"),
        help="Directory containing uspto50k_<split>_scaffold.csv",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default="train,val,test",
        help="Comma-separated split names",
    )
    parser.add_argument(
        "--column",
        type=str,
        default="reactants>reagents>production",
        help="Column name with reaction strings",
    )
    parser.add_argument(
        "--config_path",
        type=Path,
        default=Path("config"),
        help="Config directory (expects model/pretrain_graph.yaml etc.)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("uni_rxn_base.ckpt"),
        help="Path to pretrained checkpoint",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("embeddings"),
        help="Output directory for torch tensors",
    )
    parser.add_argument(
        "--need_map",
        action="store_true",
        help="Enable to rebuild atom mapping with RXNMapper",
    )
    parser.add_argument(
        "--save_prepared",
        action="store_true",
        help="Save intermediate prepared reactions (.jsonl)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run on (cuda or cpu)",
    )
    return parser.parse_args()


def init_model(config_path: Path, checkpoint: Path, device: torch.device) -> Pretrain_Graph:
    cfg = edict(
        {
            "model": yaml.load((config_path / "model" / "pretrain_graph.yaml").open("r"), Loader=Loader),
            "dataset": yaml.load((config_path / "dataset" / "pretrain.yaml").open("r"), Loader=Loader),
        }
    )
    model = Pretrain_Graph(cfg, stage="inference")
    model = model.load_from_checkpoint(str(checkpoint))
    model = model.to(device)
    model.eval()
    return model


def build_mapper(need_map: bool) -> Optional[RXNMapper]:
    if not need_map:
        return None
    if RXNMapper is None:
        raise ImportError("rxnmapper is required when need_map=True")
    return RXNMapper()


def parse_reaction(rxn: str, mapper: Optional[RXNMapper], need_map: bool) -> Optional[ReactionRecord]:
    rxn = (rxn or "").strip()
    if not rxn:
        return None
    if need_map:
        try:
            mapped = mapper.get_attention_guided_atom_maps([rxn])[0]["mapped_rxn"]
            rxn = mapped
        except Exception:
            return None
    try:
        left, mid, right = rxn.split(">")
    except ValueError:
        return None
    reactant_parts = [frag for frag in left.split(".") if frag]
    reagent_parts = [frag for frag in mid.split(".") if frag]
    product = right.strip()

    all_parts = reactant_parts + reagent_parts
    reagent_only = [frag for frag in all_parts if ":" not in frag]
    mapped_parts = [frag for frag in all_parts if ":" in frag]

    if mapped_parts:
        counts = [frag.count(":") for frag in mapped_parts]
        max_idx = counts.index(max(counts))
        main = mapped_parts[max_idx]
        subs = [frag for idx, frag in enumerate(mapped_parts) if idx != max_idx]
    elif reactant_parts:
        main = reactant_parts[0]
        subs = reactant_parts[1:]
    else:
        return None

    return {
        "main": main,
        "subs": subs,
        "reagent": ".".join(reagent_only),
        "product": product,
        "raw": rxn,
    }


def prepare_split(csv_path: Path, column: str, mapper: Optional[RXNMapper], need_map: bool) -> Tuple[List[ReactionRecord], List[int]]:
    df = pd.read_csv(csv_path)
    prepared: List[ReactionRecord] = []
    skipped: List[int] = []
    for idx, rxn in enumerate(df[column].tolist()):
        record = parse_reaction(rxn, mapper, need_map)
        if record is None:
            skipped.append(idx)
            continue
        prepared.append(record)
    return prepared, skipped


def smiles_to_mol(smiles: str) -> Optional[Chem.Mol]:
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def encode_reactions(
    reactions: Sequence[ReactionRecord],
    model: Pretrain_Graph,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    react_embeds: List[torch.Tensor] = []
    prod_embeds: List[torch.Tensor] = []
    failed: List[int] = []

    for idx, rec in enumerate(tqdm(reactions, desc="encoding")):
        reactant_smiles = [rec["main"], *rec["subs"]]
        reactant_mols = [smiles_to_mol(smi) for smi in reactant_smiles if smi]
        reactant_mols = [mol for mol in reactant_mols if mol is not None]
        product_mol = smiles_to_mol(rec["product"])
        if not reactant_mols or product_mol is None:
            failed.append(idx)
            continue

        react_fp, _ = model.generate_reactant_fp(reactant_mols, device)
        prod_fp, _ = model.generate_product_fp(product_mol, device)

        react_embeds.append(torch.sum(react_fp[:, 0, :], dim=0, keepdim=True).cpu())
        prod_embeds.append(prod_fp[:, 0, :].cpu())

    if react_embeds:
        react_tensor = torch.cat(react_embeds, dim=0)
    else:
        react_tensor = torch.empty((0, model.cfg.model.graph_head.out_size))

    if prod_embeds:
        prod_tensor = torch.cat(prod_embeds, dim=0)
    else:
        prod_tensor = torch.empty((0, model.cfg.model.graph_head.out_size))

    return react_tensor, prod_tensor, failed


def maybe_save_prepared(records: Sequence[ReactionRecord], skipped: Sequence[int], path: Path) -> None:
    output = {
        "prepared_records": records,
        "skipped_indices": list(skipped),
    }
    path.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in output["prepared_records"]))
    if skipped:
        (path.parent / f"{path.stem}_skipped.json").write_text(json.dumps(output["skipped_indices"], ensure_ascii=False, indent=2))


def main() -> None:
    args = parse_arguments()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mapper = build_mapper(args.need_map)
    model = init_model(args.config_path, args.checkpoint, device)

    split_names = [split.strip() for split in args.splits.split(",") if split.strip()]

    for split in split_names:
        csv_path = args.dataset_dir / f"uspto50k_{split}_scaffold.csv"
        if not csv_path.exists():
            print(f"Skip {split}: {csv_path} not found")
            continue
        print(f"Processing {split}: {csv_path}")
        reactions, skipped = prepare_split(csv_path, args.column, mapper, args.need_map)
        print(f"  Parsed {len(reactions)} reactions, skipped {len(skipped)}")

        if args.save_prepared:
            prepared_path = csv_path.with_suffix("_prepared.jsonl")
            maybe_save_prepared(reactions, skipped, prepared_path)

        react_tensor, prod_tensor, failed = encode_reactions(reactions, model, device)
        print(f"  Encoded tensors -> react {react_tensor.shape}, prod {prod_tensor.shape}, failed {len(failed)}")

        react_out = args.output_dir / f"rxn_encoded_react_cluster_{split}.pt"
        prod_out = args.output_dir / f"rxn_encoded_prod_cluster_{split}.pt"
        torch.save(react_tensor, react_out)
        torch.save(prod_tensor, prod_out)
        print(f"  Saved tensors: {react_out}, {prod_out}")


if __name__ == "__main__":
    main()

