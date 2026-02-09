#!/usr/bin/env python3
"""对比预存 embeddings 与实时推理得到的隐藏状态 / 投影向量的余弦相似度。"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd
import torch
import yaml
from easydict import EasyDict as edict
from rdkit import Chem
try:
    from torch.serialization import add_safe_globals  # PyTorch 2.6+
except ImportError:
    add_safe_globals = None
from yaml import Loader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TRAIN_MODULE_DIR = ROOT / "train_module"
if str(TRAIN_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_MODULE_DIR))

from train_module.Pretrain_Graph import Pretrain_Graph  # noqa: E402

ReactionRecord = Dict[str, str]
if add_safe_globals is not None:
    add_safe_globals([edict])


def parse_reaction(rxn: str) -> Optional[ReactionRecord]:
    rxn = (rxn or "").strip()
    if not rxn:
        return None
    try:
        left, mid, right = rxn.split(">")
    except ValueError:
        return None
    reactant_parts = [frag for frag in left.split(".") if frag]
    reagent_parts = [frag for frag in mid.split(".") if frag]
    product = right.strip()

    all_parts = reactant_parts + reagent_parts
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
        "product": product,
    }


def smiles_to_mols(smiles_list: Sequence[str]) -> List[Chem.Mol]:
    mols: List[Chem.Mol] = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            mols.append(mol)
    return mols


def build_model(config_path: Path, checkpoint: Path, device: torch.device) -> Pretrain_Graph:
    cfg = edict(
        {
            "model": yaml.load((config_path / "model" / "pretrain_graph.yaml").open("r"), Loader=Loader),
            "dataset": yaml.load((config_path / "dataset" / "pretrain.yaml").open("r"), Loader=Loader),
        }
    )
    model = Pretrain_Graph.load_from_checkpoint(
        str(checkpoint), cfg=cfg, stage="inference", map_location=device
    )
    model = model.to(device)
    model.eval()
    return model


def cosine(u: torch.Tensor, v: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(u.unsqueeze(0), v.unsqueeze(0)).item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="CSV 文件路径")
    parser.add_argument("--index", type=int, default=0, help="要对比的行号（0-based）")
    parser.add_argument("--prod-embedding", type=Path, required=True, help=".pt 产物 embedding")
    parser.add_argument("--react-embedding", type=Path, required=True, help=".pt 反应物 embedding")
    parser.add_argument("--checkpoint", type=Path, required=True, help="预训练权重")
    parser.add_argument("--config-path", type=Path, default=Path("config"), help="配置目录")
    parser.add_argument("--device", type=str, default="cuda", help="cuda / cpu")
    args = parser.parse_args()

    dataset_path = args.dataset
    if not dataset_path.exists() and dataset_path.suffix == ".csv":
        alt_name = dataset_path.with_name(dataset_path.stem + "_unirxnfp.csv")
        if alt_name.exists():
            dataset_path = alt_name
        else:
            raise FileNotFoundError(f"{dataset_path} 不存在，且未找到备选文件 {alt_name}")

    df = pd.read_csv(dataset_path)
    if args.index >= len(df):
        raise IndexError(f"index {args.index} 超出数据集大小 {len(df)}")
    record = parse_reaction(df.iloc[args.index]["reactants>reagents>production"])
    if record is None:
        raise ValueError("该行无法解析出有效反应")

    reactant_mols = smiles_to_mols([record["main"], *record["subs"]])
    product_mol = Chem.MolFromSmiles(record["product"])
    if not reactant_mols or product_mol is None:
        raise ValueError("RDKit 解析失败")

    device = torch.device(args.device)
    model = build_model(args.config_path, args.checkpoint, device)

    with torch.no_grad():
        react_fp, _ = model.generate_reactant_fp(reactant_mols, device)
        prod_fp, _ = model.generate_product_fp(product_mol, device)

        react_cls = react_fp[:, 0, :]
        react_hidden = react_cls.sum(dim=0)
        prod_hidden = prod_fp[0, 0, :]

        react_proj = model.reactants_head(react_hidden.unsqueeze(0)).squeeze(0)
        prod_proj = model.graph_head(prod_fp[:, 0, :]).squeeze(0)

    react_store = torch.load(args.react_embedding, map_location="cpu")[args.index].to(device)
    prod_store = torch.load(args.prod_embedding, map_location="cpu")[args.index].to(device)

    print("== Reactant ==")
    print(
        f"hidden norm={react_hidden.norm().item():.4f}, "
        f"proj norm={react_proj.norm().item():.4f}, "
        f"stored norm={react_store.norm().item():.4f}"
    )
    print(f"cos(hidden, stored)={cosine(react_hidden, react_store):.6f}")
    print(f"cos(projected, stored)={cosine(react_proj, react_store):.6f}")

    print("== Product ==")
    print(
        f"hidden norm={prod_hidden.norm().item():.4f}, "
        f"proj norm={prod_proj.norm().item():.4f}, "
        f"stored norm={prod_store.norm().item():.4f}"
    )
    print(f"cos(hidden, stored)={cosine(prod_hidden, prod_store):.6f}")
    print(f"cos(projected, stored)={cosine(prod_proj, prod_store):.6f}")


if __name__ == "__main__":
    main()
